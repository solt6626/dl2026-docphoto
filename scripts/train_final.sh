#!/usr/bin/env bash
# Trains every checkpoint of scripts/final.sh again, on all training photographs (about 13 hours on an RTX 3080).
# Run inside the container, after src.prepare, src.pages and src.testlike (README, "Train it again"):
#   docker compose run --rm dev bash scripts/train_final.sh
# A checkpoint already there is skipped, so the script can be stopped and started again.
set -euo pipefail
cd "$(dirname "$0")/.."

fit() {   # fit <config name> <seed>
  local f=(models/$1/*_foldall_seed$2.pt)
  [[ -e ${f[0]} ]] && { echo "have ${f[0]}"; return; }
  python -m src.train --fold all --seed "$2" --config "configs/$1.yaml" --out "models/$1"
}

fit vit_b_dinov3_tone5 42;                    fit vit_b_dinov3_tone5 43
fit vit_b_dinov3_page_ink_aug_soft 42;        fit vit_b_dinov3_page_ink_aug_soft 43
fit vit_b_dinov3_page_ink_aug_tl 42
fit vit_l_dinov3_page_ink_aug_soft 42;        fit vit_l_dinov3_page_ink_aug_soft 43
fit vit_l_dinov3_aug_tone 42;                 fit vit_l_dinov3_aug_tone 43;   fit vit_l_dinov3_aug_tone 44
fit convnext_t_in22k_page_aug 42
fit convnext_t_in22k_page 42
fit convnext_t_in22k_aug 42
fit vit_b_dinov3_page_ink_aug_soft_tone 42;   fit vit_b_dinov3_page_ink_aug_soft_tone 43
fit vit_l_dinov3_page_ink_aug_soft_tone 42;   fit vit_l_dinov3_page_ink_aug_soft_tone 43
fit vit_b_siglip2_page_ink_aug_soft_tone 42;  fit vit_b_siglip2_page_ink_aug_soft_tone 43
