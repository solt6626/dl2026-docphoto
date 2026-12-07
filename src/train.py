"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import (TARGET, Photos, assign_folds, cache_path, size_name, test_table, train_table, views,
                      worker_init)
from src.evaluate import predict, predict_views, rmse
from src.features import load_features
from src.loss import loss_fn
from src.model import build_model, feature_names
from src.optim import lr_at, param_groups, pull_to_start
from src.targets import aux_loss, aux_targets
from src.testlike import test_like_weights


class GradReverse(torch.autograd.Function):
    """Identity going forward; going back, the gradient times -lam (Ganin and Lempitsky, 2015).

    train.dann: the domain head learns to tell training pages from test pages,
    and the reversed gradient trains the backbone to make that impossible, so
    the usability head can only use what looks the same on both sets of phones.
    """

    @staticmethod
    def forward(ctx, x, lam: float):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def forever(dl: DataLoader):
    """The loader's batches over and over, reshuffled and re-augmented each pass (itertools.cycle would replay them)."""
    while True:
        yield from dl


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a model on one fold or on everything")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t = cfg["data"], cfg["train"]
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    arch = cfg["model"].get("arch", "smallcnn")
    # The photo measurements the head reads (src/features.py), if any; the
    # explicit list goes into the checkpoint, so predict.py reads the same ones.
    names = feature_names(cfg)
    if names:
        cfg["model"]["features"] = names
    name = f"{arch.split('.')[0]}_{size_name(d['image_size'])}{'_feat' if names else ''}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation")

    # --- 3. Data loaders. They read the 1024 px copies written by prepare.py
    # (run it first) and letterbox them to image_size grey squares. Only the
    # training loader augments and shuffles; it also drops the last, smaller
    # batch, so that every step's gradient is averaged over the same number of
    # photographs. The generator seeds the shuffling, worker_init the
    # augmentation in each worker process. With train.aux the training labels
    # carry the second targets (src/targets.py) after the usability.
    aux_w = t.get("aux", 0.0)

    def loader(rows, augment):
        y = np.column_stack([rows[TARGET], aux_targets(cfg, rows)]) if aux_w and augment else rows[TARGET]
        ds = Photos([cache_path(cfg, "train", i) for i in rows["image_id"]], y,
                    size=d["image_size"], augment=t.get("augment", True) if augment else False,
                    max_shift=t["max_shift"], colour=d.get("colour", False),
                    tone=t.get("tone", 0.0) if augment else 0.0, soften=t.get("soften", 0.0) if augment else 0.0,
                    tiles=d.get("tiles", 0), overview=d.get("overview", False),
                    extra=load_features(cfg, "train", rows["image_id"], names) if names else None)
        if augment and t.get("pseudo"):
            # train.pseudo: every test photograph joins the training photographs, labelled with an earlier
            # submission's prediction (`file`), not softened: they already come from the test phones
            assert not (aux_w or names or t.get("test_like")), "train.pseudo goes with none of aux, features, test_like"
            ids = test_table(cfg)["image_id"]
            ps = pd.read_csv(t["pseudo"]["file"]).set_index("image_id")[TARGET].loc[ids].values
            ds = ConcatDataset([ds, Photos([cache_path(cfg, "test", i) for i in ids], ps, size=d["image_size"],
                                           augment=t.get("augment", True), max_shift=t["max_shift"],
                                           colour=d.get("colour", False))])
            print(f"  + {len(ids)} test photographs labelled by {t['pseudo']['file']}")
        g = torch.Generator().manual_seed(cfg["seed"])
        sampler = None
        if augment and t.get("test_like"):          # draw the test-like photographs more often
            w = test_like_weights(t["test_like"], rows["image_id"])
            sampler = WeightedRandomSampler(torch.from_numpy(w), len(w), replacement=True, generator=g)
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=augment and sampler is None, sampler=sampler,
                          drop_last=augment, num_workers=t["num_workers"], pin_memory=True, generator=g,
                          worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)

    train_dl = loader(tr, augment=True)
    val_dl = loader(va, augment=False) if len(va) else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. SmallCNN's input statistics
    # are measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation. A
    # pretrained backbone keeps the statistics it was pretrained with.
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if arch == "smallcnn":
        mean, std = pixel_stats(Photos([cache_path(cfg, "train", i) for i in tr["image_id"]],
                                       size=d["image_size"]))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    if names:      # the measurements' statistics, from this run's training photographs only
        e = torch.from_numpy(load_features(cfg, "train", tr["image_id"], names))
        model.extra_mean.copy_(e.mean(0))
        model.extra_std.copy_(e.std(0).clamp_min(1e-6))
    model.to(dev, memory_format=torch.channels_last)     # the layout fast convolutions want

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every batch, so `total` counts batches.
    # train.layer_decay: lower rates for the backbone's lower layers (src/optim.py).
    # train.sp: the backbone is pulled back towards its pretrained weights
    # after every step (L2-SP, src/optim.py).
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("head_lr_mult", 1.0),
                                         t.get("layer_decay")))
    # train.dann {weight, hidden}: a domain head on the pooled features, fed each step one batch of training
    # pages and one of (unlabelled) test pages through GradReverse. It is not part of the model: the
    # checkpoint and prediction stay as they were.
    dann = t.get("dann")
    if dann:
        assert not (aux_w or names or t.get("ema") or t.get("sp")), "train.dann goes with none of aux, features, ema, sp"
        test_ds = Photos([cache_path(cfg, "test", i) for i in test_table(cfg)["image_id"]], size=d["image_size"],
                         augment=t.get("augment", True), max_shift=t["max_shift"], colour=d.get("colour", False))
        test_iter = forever(DataLoader(test_ds, batch_size=t["batch_size"], shuffle=True, drop_last=True,
                                       num_workers=t["num_workers"], pin_memory=True,
                                       generator=torch.Generator().manual_seed(cfg["seed"] + 1),
                                       worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0))
        hidden = dann.get("hidden", 256)
        dom_head = nn.Sequential(nn.Linear(2 * model.backbone.num_features, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1)).to(dev)
        opt.add_param_group({"params": list(dom_head.parameters()), "weight_decay": t["weight_decay"],
                             "lr": t["lr"] * t.get("head_lr_mult", 1.0), "head": True})
    total = t["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))
    sp_start = ({p: p.detach().clone() for p in model.backbone.parameters()} if t.get("sp") else None)
    # train.ema: a running average of the weights, `ema` the decay per step,
    # started after the `ema_start` fraction of the steps (until then it is a
    # copy). The average is what is validated, saved and predicted with: the
    # validation score stops improving halfway, and the average of the weights
    # over the second half is a flatter point than the weights at the end.
    ema = None
    if t.get("ema"):
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(model, decay=t["ema"], update_after_step=int(t.get("ema_start", 0.5) * total))
    final = ema.module if ema else model

    log, step = [], 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, losses, aux_losses, dom_losses, dom_accs = time.time(), [], [], [], []
        for x, e, y in train_dl:
            x, e, y = (v.to(dev, non_blocking=True) for v in (x, e, y))
            if dann:
                # one forward pass over the training batch and a test batch; the reversal grows from 0 to
                # `weight` over the run (Ganin's schedule), so the usability head settles before the push
                xt = next(test_iter)[0].to(dev, non_blocking=True)
                lam = dann["weight"] * (2 / (1 + math.exp(-10 * step / total)) - 1)
                with autocast(dev, t["amp"]):
                    logit, z = model(torch.cat([x, xt]), feats=True)
                    dom = dom_head(GradReverse.apply(z, lam)).squeeze(1).float()
                n = len(x)
                is_test = torch.cat([torch.zeros(n), torch.ones(len(xt))]).to(dev)
                dom_loss = nn.functional.binary_cross_entropy_with_logits(dom, is_test)
                loss = main = loss_fn(logit[:n], y)
                loss = loss + dom_loss          # the head learns at full strength; the backbone gets -lam of it
                dom_losses.append(dom_loss.item())
                dom_accs.append(((dom > 0).float() == is_test).float().mean().item())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                losses.append(main.item())
                continue
            # The forward pass in bfloat16 where the GPU supports it (faster,
            # half the memory); the loss in full precision.
            with autocast(dev, t["amp"]):
                out = model(x, e, aux=True) if aux_w else model(x, e)
            # MSE on the sigmoid of the logit (src/loss.py): the prediction
            # stays in [0, 1] like the label, the loss is the square of the metric.
            if aux_w:                   # plus the second targets' loss, weighted
                (logit, aux_out), (y, ya) = out, (y[:, 0], y[:, 1:])
                main, extra_loss = loss_fn(logit, y), aux_loss(aux_out, ya)
                loss = main + aux_w * extra_loss
                aux_losses.append(extra_loss.item())
            else:
                loss = main = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sp_start is not None:
                pull_to_start(opt, sp_start, t["sp"])
            sched.step()
            step += 1
            if ema:
                ema.update(model, step=step)
            losses.append(main.item())
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold.
        row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(losses)),
               "seconds": round(time.time() - start)}
        if aux_losses:
            row["train_aux"] = float(np.mean(aux_losses))
        if dom_losses:                  # how well the domain head still tells the two sets apart (0.5: not at all)
            row["dom_loss"], row["dom_acc"] = float(np.mean(dom_losses)), float(np.mean(dom_accs))
        if val_dl is not None:
            row["val_rmse"] = rmse(va[TARGET], predict(final, val_dl, t["amp"]))
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = final                                   # the running average, with train.ema
    torch.save({"config": cfg, "state_dict": model.state_dict(), "fold": a.fold},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = predict(model, val_dl, t["amp"])
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        if t.get("tta"):
            # train.tta: the prediction is the mean over every view that keeps the
            # canvas's shape (src/data.py); the single view is kept beside it.
            res["pred_single"] = p
            res["pred"] = predict_views(model, val_dl.dataset, views(d["image_size"]), t["batch_size"],
                                        t["num_workers"], t["amp"])
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
