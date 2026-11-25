"""The networks, how the config builds them, and how a checkpoint gives them back.

Two kinds, chosen by `model.arch` in the config:

* `smallcnn` (the default): lab 4's SmallCNN, trained from scratch: the reference.
* any torchvision classification backbone (`resnet18`, `resnet34`,
  `efficientnet_b2`, `convnext_tiny`, ...), started from its ImageNet weights
  and given a new one-number head (`Pretrained`).

Every network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch.utils.checkpoint import checkpoint_sequential

# ImageNet's channel statistics: the pretrained weights expect inputs standardised with them.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def init_head(head: nn.Linear, prior: float) -> None:
    """Tiny weights and the bias at logit(prior): step 0 predicts the training mean, not 0.5."""
    p = min(max(float(prior), 1e-3), 1 - 1e-3)
    nn.init.normal_(head.weight, std=1e-3)
    nn.init.constant_(head.bias, math.log(p / (1 - p)))


def pool_avgmax(f: torch.Tensor) -> torch.Tensor:
    """Mean over all positions ("how sharp is the page overall") beside the maximum ("the worst region")."""
    return torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)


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

        # He initialisation for the ReLU stack (lecture 4).
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        init_head(self.head, prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        return self.head(self.drop(pool_avgmax(f))).squeeze(1)


def backbone(arch: str, pretrained: bool) -> tuple[nn.Module, int]:
    """A torchvision classifier without its classification layer, and the width of its features.

    `pretrained` loads torchvision's default ImageNet weights (from
    TORCH_HOME/hub/checkpoints when they are there, otherwise downloaded);
    rebuilding a trained model from a checkpoint passes False, so prediction
    needs no network.
    """
    net = getattr(torchvision.models, arch)(weights="DEFAULT" if pretrained else None)
    if hasattr(net, "fc"):                                  # ResNet, ResNeXt, RegNet
        width = net.fc.in_features
        features = nn.Sequential(*list(net.children())[:-2])
    elif hasattr(net, "features") and hasattr(net, "classifier"):   # EfficientNet, ConvNeXt, MobileNet
        width = next(m for m in net.classifier.modules() if isinstance(m, nn.Linear)).in_features
        features = net.features
    else:
        raise ValueError(f"do not know how to take the head off {arch}")
    return features, width


class Pretrained(nn.Module):
    """An ImageNet backbone with a new head: average and maximum pooling, dropout, one logit.

    A grey input is repeated into the three channels the pretrained stem
    expects; either way it is standardised with ImageNet's statistics, which
    are stored as buffers so that the checkpoint carries them.
    """

    def __init__(self, arch: str, pretrained: bool = True, dropout: float = 0.0, prior: float = 0.5,
                 outputs: int = 1, checkpointing: bool = False):
        super().__init__()
        self.features, width = backbone(arch, pretrained)
        # Gradient checkpointing: keep only each stage's input during the
        # forward pass and recompute the rest in the backward pass. A third
        # more compute for a fraction of the memory, which is what lets a
        # bigger backbone train at high resolution on 10 GB. Same result.
        self.checkpointing = checkpointing
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, outputs)     # 2: usability and the human rating (src/loss.py)
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        init_head(self.head, prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.in_mean) / self.in_std
        if self.checkpointing and self.training:
            f = checkpoint_sequential(self.features, len(self.features), x, use_reentrant=False)
        else:
            f = self.features(x)
        out = self.head(self.drop(pool_avgmax(f).float()))
        return out.squeeze(1) if out.shape[1] == 1 else out


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    m = cfg["model"]
    arch = m.get("arch", "smallcnn")
    if arch == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    return Pretrained(arch, pretrained=pretrained and m.get("pretrained", True),
                      dropout=m.get("dropout", 0.0), prior=prior,
                      outputs=2 if cfg["train"].get("aux_weight", 0) else 1,
                      checkpointing=m.get("checkpointing", False))


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)      # the weights come from the checkpoint
    model.load_state_dict(ck["state_dict"])
    return model, cfg
