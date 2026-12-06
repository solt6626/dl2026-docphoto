#!/usr/bin/env bash
# The two selected submissions, from the checkpoints of the README's "Checkpoints" section
# (downloaded to models/<config name>/, or trained again with scripts/train_final.sh).
# Run inside the container, after src.prepare and both src.pages runs (README, "The data"):
#   docker compose run --rm dev bash scripts/final.sh
# A checkpoint given n times counts n times in the average (src.predict runs it once).
set -euo pipefail
cd "$(dirname "$0")/.."

rep() { local n=$1 f=$2; for _ in $(seq "$n"); do echo "$f"; done; }
B=vit_base_patch16_dinov3; L=vit_large_patch16_dinov3; C=convnext_tiny

common() {   # every model of both submissions except the page ViT-L
  rep 3 models/vit_b_dinov3/${B}_768_foldall_seed42.pt
  rep 3 models/vit_b_dinov3/${B}_768_foldall_seed43.pt
  rep 3 models/vit_b_dinov3_page_ink_aug_soft/${B}_896x640_foldall_seed42.pt
  rep 3 models/vit_b_dinov3_page_ink_aug_soft/${B}_896x640_foldall_seed43.pt
  rep 3 models/vit_b_dinov3_page_ink_aug_tl/${B}_896x640_foldall_seed42.pt
  for s in 42 43 44; do rep 4 models/vit_l_dinov3_aug/${L}_768_foldall_seed$s.pt; done
  rep 3 models/convnext_t_in22k_page_aug/${C}_896x640_foldall_seed42.pt
  rep 3 models/convnext_t_in22k_page/${C}_896x640_foldall_seed42.pt
  rep 3 models/convnext_t_in22k_aug/${C}_768_foldall_seed42.pt
}

# c4: the page ViT-L softened like the test phones (two seeds), public RMSE 0.10230
python -m src.predict $(common) \
  $(rep 6 models/vit_l_dinov3_page_ink_aug_soft/${L}_896x640_foldall_seed42.pt) \
  $(rep 6 models/vit_l_dinov3_page_ink_aug_soft/${L}_896x640_foldall_seed43.pt) \
  --batch-size 16 --out submissions/c4_c2_lsoft.csv

# c2: the same with the plain page ViT-L (three seeds), public RMSE 0.10235
python -m src.predict $(common) \
  $(for s in 42 43 44; do rep 4 models/vit_l_dinov3_page_ink_aug/${L}_896x640_foldall_seed$s.pt; done) \
  --batch-size 16 --out submissions/c2_f3_soft2seeds_tl.csv
