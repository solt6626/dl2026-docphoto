"""Step 27: the average's weights chosen per page type, scored out of fold like scripts/oof.py.

    python scripts/pagetype.py models/pagetype_features.npz \
        models/vit_b_dinov3:6:1 models/vit_b_dinov3_page_ink_aug_soft:6:0 models/vit_l_dinov3_page_ink_aug:12:0 \
        models/vit_l_dinov3_aug:12:1 models/convnext_t_in22k_page_aug:1:2 models/convnext_t_in22k_page:1:2 \
        models/convnext_t_in22k_aug:1:2 models/vit_b_dinov3_page_ink_aug_soft_tone:3:0

Each model is folder:weight:group (0 page ViTs, 1 whole-photo ViTs, 2 ConvNeXts), folders as in scripts/oof.py.
1. Page type (prose, receipt, sparse, table, two-column) from the page ViT-B's features
   (scripts/pagetype_features.py): standardise, PCA to 128, logistic regression. Out of fold by layout (5 groups).
2. Per type, each group's weight is moved by one factor (softmax around the step's own weights, L2 1e-5), with each
   group's share over the training type mix held at the step's share. Fitted on 4 of 5 layout groups, applied to the
   5th with the classifier's probabilities, as on the test photographs.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TYPES = ["prose", "receipt", "sparse", "table", "twocol"]


def folds(folder: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(folder) / "*_fold[0-3]_seed42_val.csv")))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} fold files, need 4")
    return pd.concat(pd.read_csv(f).assign(fold=int(f.split("_fold")[1][0])) for f in files).set_index("image_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("features")
    ap.add_argument("models", nargs="+", help="folder:weight:group")
    a = ap.parse_args()
    parts = [m.rsplit(":", 2) for m in a.models]
    runs = [folds(f) for f, _, _ in parts]
    d = runs[0][["usability", "eval_ok", "fold"]].copy()
    P = np.column_stack([r.loc[d.index, "pred"].values for r in runs])
    y, ok, fold = d["usability"].values, d["eval_ok"].values == 1, d["fold"].values
    w0 = np.array([float(w) for _, w, _ in parts]); w0 /= w0.sum()
    G = np.array([int(g) for _, _, g in parts]); Gm = np.eye(3)[G]; w0g = w0 @ Gm
    tr = pd.read_csv("data/raw/train.csv").set_index("image_id").loc[d.index]
    t = tr["family"].map({f: i for i, f in enumerate(TYPES)}).values
    layout = np.zeros(len(y), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(y, y, tr["layout_id"].values)):
        layout[te] = k

    z = np.load(a.features)
    Z = pd.DataFrame(z["z_train"], index=z["ids_train"]).loc[d.index].values
    Q = np.zeros((len(y), 5))
    for k in range(5):
        m = layout == k
        clf = make_pipeline(StandardScaler(), PCA(128, random_state=0), LogisticRegression(C=0.1, max_iter=3000))
        Q[m] = clf.fit(Z[~m], t[~m]).predict_proba(Z[m])
    print(f"page type right on unseen layouts: {(Q.argmax(1) == t).mean():.3f}")

    mix = np.bincount(t, minlength=5) / len(t)

    def weights(th):
        s = np.log(w0)[None] + th.reshape(5, 3)[:, G]
        W = np.exp(s - s.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True)

    def fit(idx):
        def loss(th):
            W = weights(th)
            p = (W[t[idx]] * P[idx]).sum(1)
            return ((p - y[idx]) ** 2).mean() + 1e-5 * (th ** 2).sum() + 10 * (((mix @ W) @ Gm - w0g) ** 2).sum()
        return weights(minimize(loss, np.zeros(15), method="L-BFGS-B").x)

    per_type = np.zeros(len(y))
    for k in range(5):
        m = layout == k
        per_type[m] = ((Q[m] @ fit(ok & ~m)) * P[m]).sum(1)
    for name, p in (("the step's weights", P @ w0), ("weights per page type", per_type)):
        e = (p - y) ** 2
        per_fold = " / ".join(f"{np.sqrt(e[ok & (fold == k)].mean()):.4f}" for k in range(4))
        print(f"{name:22s} folds {per_fold}   out-of-fold {np.sqrt(e[ok].mean()):.4f}")


if __name__ == "__main__":
    main()
