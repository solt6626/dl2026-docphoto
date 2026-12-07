"""The page ViT-B's pooled features of every training and test photograph, for scripts/pagetype.py (step 27).

    docker compose run --rm dev python scripts/pagetype_features.py models/vit_b_dinov3_page_ink_aug_soft/vit_base_patch16_dinov3_896x640_foldall_seed42.pt

Writes models/pagetype_features.npz: the head's input (mean and max of the patch tokens, 1536 numbers) for one
plain view of each page.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import Photos, cache_path, test_table, train_table  # noqa: E402
from src.model import load_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="models/pagetype_features.npz")
    a = ap.parse_args()
    model, cfg = load_checkpoint(a.checkpoint)
    model = model.cuda().eval()
    out = {}
    for split, table in (("train", train_table), ("test", test_table)):
        ids = table(cfg)["image_id"].tolist()
        ds = Photos([cache_path(cfg, split, i) for i in ids], size=cfg["data"]["image_size"])
        zs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _, _ in DataLoader(ds, batch_size=4, num_workers=4):
                zs.append(model(x.cuda(), feats=True)[1].float().cpu().numpy())
        out[f"ids_{split}"], out[f"z_{split}"] = np.array(ids), np.concatenate(zs)
        print(split, out[f"z_{split}"].shape)
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
