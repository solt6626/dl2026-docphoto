#!/usr/bin/env python3
"""Seconds per training step and peak GPU memory of some backbones at one input size.

    python scripts/probe.py --height 1536 --width 1152 --batch 8 resnet18 resnet34 efficientnet_b2
    python scripts/probe.py ... --checkpointing convnext_tiny

Random inputs, a few steps each: for choosing what fits into the GPU before a
real run, not a result.
"""
from __future__ import annotations

import argparse
import time

import torch

from src.config import autocast, device
from src.loss import loss_fn
from src.model import Pretrained


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archs", nargs="+")
    ap.add_argument("--height", type=int, default=1536)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()
    dev = device()
    for arch in a.archs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            m = Pretrained(arch, pretrained=False, checkpointing=a.checkpointing).to(dev, memory_format=torch.channels_last).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            x = torch.rand(a.batch, a.channels, a.height, a.width, device=dev).contiguous(memory_format=torch.channels_last)
            y = torch.rand(a.batch, device=dev)
            for i in range(a.steps):
                if i == 2:
                    torch.cuda.synchronize()
                    t = time.time()
                with autocast(dev):
                    out = m(x)
                loss = loss_fn(out, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = (time.time() - t) / (a.steps - 2)
            print(f"{arch:22s} {dt:.3f} s/step  {dt / a.batch * 1400:.0f} s/epoch(1400)  "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{arch:22s} out of memory", flush=True)
        finally:
            m = opt = x = out = loss = None


if __name__ == "__main__":
    main()
