#!/usr/bin/env bash
# The two selected submissions, from the checkpoints of the README's "Checkpoints" section
# (downloaded to models/<config name>/, or trained again with scripts/train_final.sh).
# Run inside the container, after src.prepare and both src.pages runs (README, "The data"):
#   docker compose run --rm dev bash scripts/final.sh
# A checkpoint given n times counts n times in the average (src.predict runs it once).
set -euo pipefail
cd "$(dirname "$0")/.."

rep() { local n=$1 f=$2; for _ in $(seq "$n"); do echo "$f"; done; }
B=vit_base_patch16_dinov3; L=vit_large_patch16_dinov3; C=convnext_tiny; G=vit_base_patch16_siglip_512

# c32: the average of 19 checkpoints (EXPERIMENTS step 33), public RMSE 0.10117
python -m src.predict \
  $(for s in 42 43; do rep 6 models/vit_b_dinov3_tone5/${B}_768_foldall_seed$s.pt; done) \
  $(for s in 42 43; do rep 6 models/vit_b_dinov3_page_ink_aug_soft/${B}_896x640_foldall_seed$s.pt; done) \
  $(rep 6 models/vit_b_dinov3_page_ink_aug_tl/${B}_896x640_foldall_seed42.pt) \
  $(for s in 42 43; do rep 12 models/vit_l_dinov3_page_ink_aug_soft/${L}_896x640_foldall_seed$s.pt; done) \
  $(for s in 42 43 44; do rep 8 models/vit_l_dinov3_aug_tone/${L}_768_foldall_seed$s.pt; done) \
  $(rep 6 models/convnext_t_in22k_page_aug/${C}_896x640_foldall_seed42.pt) \
  $(rep 6 models/convnext_t_in22k_page/${C}_896x640_foldall_seed42.pt) \
  $(rep 6 models/convnext_t_in22k_aug/${C}_768_foldall_seed42.pt) \
  $(for s in 42 43; do rep 6 models/vit_b_dinov3_page_ink_aug_soft_tone/${B}_896x640_foldall_seed$s.pt; done) \
  $(for s in 42 43; do rep 6 models/vit_l_dinov3_page_ink_aug_soft_tone/${L}_896x640_foldall_seed$s.pt; done) \
  $(for s in 42 43; do rep 3 models/vit_b_siglip2_page_ink_aug_soft_tone/${G}_896x640_foldall_seed$s.pt; done) \
  --batch-size 16 --out submissions/c32_c31_phototone5.csv

# c48: c32 spread around each photo shape's mean by 1.055 and lowered by 0.0065 (step 44), public RMSE 0.09969
python scripts/shape_shift.py submissions/c32_c31_phototone5.csv submissions/c48_c32_stretch_down.csv \
  --stretch 1.055 --d43 -0.0065 --d169 -0.0065 --d21 -0.0065

# c47: c32 spread by 1.04 only, no shift (step 44), public RMSE 0.10007
python scripts/shape_shift.py submissions/c32_c31_phototone5.csv submissions/c47_c32_stretch.csv --stretch 1.04
