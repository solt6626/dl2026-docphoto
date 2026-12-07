"""The networks, how the config builds them, and how a checkpoint gives them back.

Two kinds, chosen by `model.arch` in the config:

* `smallcnn` (the default): lab 4's SmallCNN, trained from scratch;
* any timm backbone (`convnext_tiny.fb_in22k_ft_in1k`, `efficientnet_b3.ra2_in1k`,
  ...; `timm.list_models(pretrained=True)` lists them), started from its
  pretrained weights and given the same head as SmallCNN (`Pretrained`).

Every network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import timm
import torch
import torch.nn as nn


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def init_head(head: nn.Linear, prior: float) -> None:
    """Tiny weights and the bias at logit(prior), so that step 0 predicts the training mean instead of 0.5."""
    p = min(max(float(prior), 1e-3), 1 - 1e-3)
    nn.init.normal_(head.weight, std=1e-3)
    nn.init.constant_(head.bias, math.log(p / (1 - p)))


def pool_avgmax(f: torch.Tensor) -> torch.Tensor:
    """(N, C, ...) -> (N, 2C): the mean over all positions beside the maximum.

    The mean says how sharp the page is overall, the maximum how strong the
    strongest response is anywhere.
    """
    f = f.flatten(2)
    return torch.cat([f.mean(2), f.amax(2)], dim=1)


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        init_head(self.head, prior)

    def forward(self, x: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)       # SmallCNN ignores the measurements
        return self.head(self.drop(pool_avgmax(f))).squeeze(1)


class Pretrained(nn.Module):
    """A timm backbone without its classifier, then SmallCNN's head: average and maximum pooling, one logit.

    The grey input is repeated into the three channels the pretrained stem
    expects (a colour input already has them), then standardised with the statistics the backbone was pretrained
    with. Those are stored as buffers, so the checkpoint carries them.

    `kwargs` go to timm.create_model, for example `img_size` for a vision
    transformer. `checkpointing` turns on gradient checkpointing: only some
    activations are kept in the forward pass and the rest are recomputed in
    the backward pass. That costs about a third more compute and saves most of
    the memory, without changing the result.

    `n_extra` > 0 adds that many measurements of the photograph (src/features.py)
    to the head's input, beside the pooled image features. They are
    standardised with the training photographs' mean and standard deviation
    (buffers filled by train.py, so the checkpoint carries them) and clipped at
    5 standard deviations. `head_hidden` > 0 puts one hidden layer of that
    width in the head, so that measurements and image features can interact.

    `n_aux` > 0 adds a second linear head with that many outputs on the same
    pooled features, for the second targets of src/targets.py. Only training
    asks for it (`aux=True`); otherwise the network returns the usability logit alone.

    `tiles`: the input is (N, tiles, C, H, W), several squares of one page
    (src/data.py `text_tiles`). Each goes through the backbone and is pooled on
    its own; the head then reads the mean and the maximum of those over the
    tiles: how the page reads in general, and how badly its worst square does.
    With `overview` the first tile is the whole page shrunk; its features go
    to the head on their own, beside the other tiles' mean and maximum.
    """

    def __init__(self, arch: str, pretrained: bool = True, dropout: float = 0.0, prior: float = 0.5,
                 checkpointing: bool = False, kwargs: dict | None = None, n_extra: int = 0,
                 head_hidden: int = 0, n_aux: int = 0, tiles: bool = False, overview: bool = False):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0, global_pool="",
                                          **(kwargs or {}))
        if checkpointing:
            self.backbone.set_grad_checkpointing(True)
        data = self.backbone.pretrained_cfg
        self.register_buffer("in_mean", torch.tensor(data.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(data.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        self.n_extra = n_extra
        self.register_buffer("extra_mean", torch.zeros(n_extra))
        self.register_buffer("extra_std", torch.ones(n_extra))
        self.drop = nn.Dropout(dropout)
        self.tiles, self.overview = tiles, overview
        parts = 1                             # pooled feature sets the head reads
        if tiles:
            parts = 3 if overview else 2
        width = 2 * self.backbone.num_features * parts + n_extra
        last = nn.Linear(head_hidden or width, 1)
        self.head = nn.Sequential(nn.Linear(width, head_hidden), nn.GELU(), last) if head_hidden else last
        init_head(last, prior)
        self.aux_head = nn.Linear(width, n_aux) if n_aux else None

    def forward(self, x: torch.Tensor, extra: torch.Tensor | None = None, aux: bool = False, feats: bool = False):
        n = x.shape[0]
        if self.tiles:                        # (N, tiles, C, H, W): every tile on its own through the backbone
            x = x.flatten(0, 1)
        x = (x.expand(-1, 3, -1, -1) - self.in_mean) / self.in_std
        f = self.backbone.forward_features(x)
        if f.ndim == 3:                       # a transformer's tokens (N, L, C): drop the class/register tokens
            f = f[:, getattr(self.backbone, "num_prefix_tokens", 0):].transpose(1, 2)
        elif getattr(self.backbone, "output_fmt", "NCHW") == "NHWC":
            f = f.permute(0, 3, 1, 2)
        z = pool_avgmax(f).float()
        if self.tiles:                        # the tiles' mean and maximum, per page
            z = z.view(n, -1, z.shape[1])
            whole = [z[:, 0]] if self.overview else []
            z = z[:, 1:] if self.overview else z
            z = torch.cat(whole + [z.mean(1), z.amax(1)], dim=1)
        if self.n_extra:
            e = ((extra.float() - self.extra_mean) / self.extra_std).clamp(-5, 5)
            z = torch.cat([z, e], dim=1)
        z = self.drop(z)
        logit = self.head(z).squeeze(1)
        if feats:                             # train.dann: the pooled features too, for the domain head
            return logit, z
        return (logit, self.aux_head(z)) if aux else logit


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    m = cfg["model"]
    arch = m.get("arch", "smallcnn")
    if arch == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    model = Pretrained(arch, pretrained=pretrained, dropout=m.get("dropout", 0.0), prior=prior,
                       checkpointing=m.get("checkpointing", False), kwargs=m.get("kwargs"),
                       n_extra=len(feature_names(cfg)), head_hidden=m.get("head_hidden", 0),
                       n_aux=aux_outputs(cfg), tiles=bool(cfg.get("data", {}).get("tiles")),
                       overview=bool(cfg.get("data", {}).get("overview")))
    if pretrained and m.get("init"):
        # model.init: the backbone's weights after src/pretrain.py, instead of timm's
        model.backbone.load_state_dict(torch.load(m["init"], map_location="cpu", weights_only=False)["backbone"])
    return model


def aux_outputs(cfg: dict) -> int:
    """Outputs of the second head: those of src/targets.py with `train.aux` > 0, else none."""
    if not cfg.get("train", {}).get("aux"):
        return 0
    from src.targets import N_OUTPUTS
    return N_OUTPUTS


def feature_names(cfg: dict) -> list[str]:
    """The measurements the model reads: `model.features` is false/absent, true (all of them) or a list."""
    f = cfg["model"].get("features")
    if not f:
        return []
    if f is True:
        from src.features import FEATURES
        return list(FEATURES)
    return list(f)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)      # the weights come from the checkpoint: no download
    sd = ck["state_dict"]
    for k, v in model.state_dict().items():         # checkpoints from before the measurements lack their empty buffers
        if k not in sd and v.numel() == 0:
            sd[k] = v
    model.load_state_dict(sd)
    return model, cfg
