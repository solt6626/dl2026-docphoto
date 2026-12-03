"""Pretraining on the photographs without their labels, the test photographs included: masked patch painting.

    python -m src.pretrain --config configs/vit_b_dinov3_page_ink_aug_mim.yaml

The competition allows pretraining on the test photographs as long as no
label is used; every prediction afterwards still comes from its own photograph
alone. This continues the backbone's pretraining on the training and the test
photographs, as the network sees them (the config's data section), before the
usual training with labels starts from it (`model.init`).

The task is SimMIM's (Xie et al., 2022): half of the page, in random squares of
`mask_size` px, is hidden from the backbone (those patch tokens are replaced by
a learned mask token), and a linear layer on the backbone's output paints the
hidden pixels back from the rest of the page. Each 16 px patch is standardised
on its own, so the loss is about strokes and edges, not about brightness; a
blank patch is not blown up into its noise. To paint a hidden stroke back, the
network has to know how sharp the strokes around it are and how big the
letters, the things the usability depends on, and it learns that on the test
photographs' own light, shadows and backgrounds.

`pretrain.target: features` paints back, instead of the pixels, what the
backbone as it was before this run (frozen, seeing the whole page) outputs for
the hidden patches, layer-normed (as in data2vec, Baevski et al., 2022). Pixels
pull a pretrained backbone towards what painting needs and away from what it
knew; its own features keep it where it was, while it gets used to the test
photographs.

`pretrain.task: rank` asks for something closer to the label instead (as in
RankIQA, Liu et al., 2017): every page is shown twice, the second time made
harder to read by one degradation of src/data.py (blur, motion, a lower
resolution, noise, JPEG; `RankPairs`), and the network, with its usual head,
has to give the easier one the higher score (a logistic loss on the
difference). Which page is the harder one is known without any label, so the
test photographs take part as well. Painting pixels back only asked how the
strokes look; ranking asks how readable they are, and on the test
photographers' own pages.

Plain vision transformers only for the painting (the patch tokens are what gets
hidden). The backbone's weights, and nothing else, go to `pretrain.out`.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import DEGRADATIONS, Photos, RankPairs, cache_path, size_name, test_table, train_table, worker_init
from src.model import build_model
from src.optim import lr_at


def patches(x: torch.Tensor, p: int) -> torch.Tensor:
    """(N, 1, H, W) grey -> (N, H/p * W/p, p*p), row by row like the tokens; each patch standardised."""
    n = x.shape[0]
    t = x[:, 0].unfold(1, p, p).unfold(2, p, p).reshape(n, -1, p * p)
    return (t - t.mean(-1, keepdim=True)) / t.std(-1, keepdim=True).clamp_min(0.02)


def random_mask(n: int, grid: tuple[int, int], unit: int, ratio: float, dev) -> torch.Tensor:
    """(n, gh, gw) booleans over the patch grid: squares of `unit` patches, `ratio` of them hidden."""
    gh, gw = grid
    uh, uw = math.ceil(gh / unit), math.ceil(gw / unit)
    k = round(ratio * uh * uw)
    order = torch.rand(n, uh * uw, device=dev).argsort(1)
    m = torch.zeros(n, uh * uw, dtype=torch.bool, device=dev)
    m.scatter_(1, order[:, :k], True)
    m = m.view(n, uh, uw).repeat_interleave(unit, 1).repeat_interleave(unit, 2)
    return m[:, :gh, :gw]


def rank(cfg: dict) -> None:
    """`pretrain.task: rank`: the easier of two versions of the same page must get the higher score."""
    d, t, pt = cfg["data"], cfg["train"], cfg["pretrain"]
    arch = cfg["model"]["arch"]
    name = f"{arch.split('.')[0]}_{size_name(d['image_size'])}_rank"
    tracking.start({**cfg, "out": pt["out"]}, name, group=Path(pt["out"]).stem, job_type="pretrain")
    seed_everything(cfg["seed"])

    paths = ([cache_path(cfg, "train", i) for i in train_table(cfg)["image_id"]]
             + [cache_path(cfg, "test", i) for i in test_table(cfg)["image_id"]])
    ds = RankPairs(paths, size=d["image_size"], max_shift=t["max_shift"], gap=pt.get("gap", 0.15))
    dl = DataLoader(ds, batch_size=pt.get("batch_size", t["batch_size"]), shuffle=True, drop_last=True,
                    num_workers=t["num_workers"], pin_memory=True,
                    generator=torch.Generator().manual_seed(cfg["seed"]),
                    worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)
    print(f"{name}: {len(ds)} pages ({len(paths) - len(train_table(cfg))} of them test), no labels")

    dev = device()
    model = build_model({**cfg, "model": {k: v for k, v in cfg["model"].items() if k != "init"}}).to(dev)
    bb = model.backbone
    decay = [q for q in bb.parameters() if q.ndim > 1]
    rest = [q for q in bb.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"], "lr": pt["lr"]},
                             {"params": rest, "weight_decay": 0.0, "lr": pt["lr"]},
                             {"params": model.head.parameters(), "weight_decay": 0.0,
                              "lr": pt["lr"] * t.get("head_lr_mult", 1.0)}])
    total = pt["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))

    for epoch in range(1, pt["epochs"] + 1):
        model.train()
        start, losses, right = time.time(), [], np.zeros((2, len(DEGRADATIONS)))
        for a, b, kind in dl:
            n = a.shape[0]
            x = torch.cat([a, b]).to(dev, non_blocking=True)
            with autocast(dev, t["amp"]):
                s = model(x).float()
            diff = s[:n] - s[n:]                       # easier minus harder: should be positive
            loss = F.softplus(-diff).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            np.add.at(right, (0, kind.numpy()), (diff > 0).cpu().numpy())
            np.add.at(right, (1, kind.numpy()), 1)
        acc = right[0] / right[1].clip(1)
        row = {"epoch": epoch, "rank_loss": float(np.mean(losses)), "rank_acc": float(right[0].sum() / right[1].sum()),
               **{f"acc_{k}": float(v) for k, v in zip(DEGRADATIONS, acc)}, "seconds": round(time.time() - start)}
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)

    out = Path(pt["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": bb.state_dict(), "config": cfg}, out)
    tracking.finish({"rank_loss": row["rank_loss"], "rank_acc": row["rank_acc"]})
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg["pretrain"].get("task") == "rank":
        rank(cfg)
        return
    d, t, pt = cfg["data"], cfg["train"], cfg["pretrain"]
    arch = cfg["model"]["arch"]
    name = f"{arch.split('.')[0]}_{size_name(d['image_size'])}_mim"
    tracking.start({**cfg, "out": pt["out"]}, name, group=Path(pt["out"]).stem, job_type="pretrain")
    seed_everything(cfg["seed"])

    # every photograph, training and test, without a label
    paths = ([cache_path(cfg, "train", i) for i in train_table(cfg)["image_id"]]
             + [cache_path(cfg, "test", i) for i in test_table(cfg)["image_id"]])
    ds = Photos(paths, size=d["image_size"], augment=t.get("augment", True), max_shift=t["max_shift"],
                colour=d.get("colour", False))
    dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=True, num_workers=t["num_workers"],
                    pin_memory=True, generator=torch.Generator().manual_seed(cfg["seed"]),
                    worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)
    print(f"{name}: {len(ds)} photographs ({len(paths) - len(train_table(cfg))} of them test), no labels")

    dev = device()
    # timm's pretrained backbone and its input standardisation (model.init is what this run writes)
    model = build_model({**cfg, "model": {k: v for k, v in cfg["model"].items() if k != "init"}}).to(dev)
    bb = model.backbone
    p = bb.patch_embed.patch_size[0]
    teacher = None
    if pt.get("target", "pixels") == "features":   # the backbone as it is now, frozen, without the mask hook
        teacher = copy.deepcopy(bb).eval().requires_grad_(False)
        teacher.set_grad_checkpointing(False)
    token = nn.Parameter(torch.zeros(bb.embed_dim, device=dev))
    nn.init.normal_(token, std=0.02)
    channels = 3 if d.get("colour") else 1
    head = nn.Linear(bb.embed_dim, p * p * channels if teacher is None else bb.embed_dim).to(dev)
    state = {}
    # the hidden patches' tokens become the mask token, right after the patch embedding (N, H, W, C)
    bb.patch_embed.register_forward_hook(
        lambda mod, inp, out: torch.where(state["mask"][..., None], token.to(out.dtype), out))

    mult = t.get("head_lr_mult", 1.0)
    decay = [q for q in bb.parameters() if q.ndim > 1]
    rest = [q for q in bb.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"], "lr": pt["lr"]},
                             {"params": rest, "weight_decay": 0.0, "lr": pt["lr"]},
                             {"params": [token, *head.parameters()], "weight_decay": 0.0, "lr": pt["lr"] * mult}])
    total = pt["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))

    for epoch in range(1, pt["epochs"] + 1):
        model.train()
        start, losses = time.time(), []
        for x, _, _ in dl:
            x = x.to(dev, non_blocking=True)
            grid = (x.shape[2] // p, x.shape[3] // p)
            state["mask"] = random_mask(x.shape[0], grid, pt["mask_size"] // p, pt["mask_ratio"], dev)
            with autocast(dev, t["amp"]):
                xn = (x.expand(-1, 3, -1, -1) - model.in_mean) / model.in_std
                f = bb.forward_features(xn)[:, bb.num_prefix_tokens:]
                pred = head(f).float()
            if teacher is None:
                target = torch.cat([patches(x[:, c:c + 1], p) for c in range(x.shape[1])], -1)
            else:
                with torch.no_grad(), autocast(dev, t["amp"]):
                    target = teacher.forward_features(xn)[:, bb.num_prefix_tokens:]
                target = F.layer_norm(target.float(), target.shape[-1:])
            m = state["mask"].flatten(1)
            loss = ((pred - target) ** 2).mean(-1)[m].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*bb.parameters(), token, *head.parameters()], 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "mim_loss": float(np.mean(losses)), "seconds": round(time.time() - start)}
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)

    out = Path(pt["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": bb.state_dict(), "config": cfg}, out)
    tracking.finish({"mim_loss": row["mim_loss"]})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
