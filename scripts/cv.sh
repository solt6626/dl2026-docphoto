#!/usr/bin/env bash
# Train the four group_strict folds of one config, then print the out-of-fold RMSE.
#   bash scripts/cv.sh configs/<name>.yaml models/<name> [extra args for src.train]
set -euo pipefail
cfg=$1; out=$2; shift 2
for k in 0 1 2 3; do
  python -m src.train --fold "$k" --config "$cfg" --out "$out" "$@"
done
python scripts/oof.py "$out"
