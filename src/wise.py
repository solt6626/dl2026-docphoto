"""WiSE-FT (Wortsman et al., 2022): a fine-tuned checkpoint's backbone blended with the pretrained one it started from.

    python -m src.wise <checkpoint.pt> --alpha 0.9 --out <blended.pt>

The backbone becomes alpha * fine-tuned + (1 - alpha) * pretrained (the timm
weights the checkpoint's config names); the head stays the fine-tuned one. The
result is an ordinary checkpoint: src.predict and src.evaluate take it as it is.
Fine-tuning on 1841 photographs of one crowd's phones may forget what the
pretrained network knew about other images; the blend keeps part of it.
"""
from __future__ import annotations

import argparse

import timm
import torch

from src.model import load_checkpoint


def blend(path: str, alpha: float):
    """The model of checkpoint `path` with its backbone blended, and its config."""
    model, cfg = load_checkpoint(path)
    base = timm.create_model(cfg["model"]["arch"], pretrained=True, num_classes=0, global_pool="").state_dict()
    model.backbone.load_state_dict({k: (alpha * v.float() + (1 - alpha) * base[k].float()).to(v.dtype)
                                    if v.is_floating_point() else v
                                    for k, v in model.backbone.state_dict().items()})
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model, _ = blend(a.checkpoint, a.alpha)
    torch.save({**ck, "state_dict": model.state_dict(), "wise_alpha": a.alpha}, a.out)
    print(f"{a.checkpoint} blended at {a.alpha} -> {a.out}")


if __name__ == "__main__":
    main()
