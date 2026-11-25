#!/usr/bin/env bash
# Train the networks of a submission on every training photograph, predict the test
# photographs with all of them (the mean), and check the file.
#
#   bash scripts/final.sh submissions/<name>.csv configs/<a>.yaml [configs/<b>.yaml ...]
#
# Each config is trained once with --fold all into models/final/<config name>/, the
# same number of epochs as its fold runs, so the fold scores in EXPERIMENTS.md
# measure exactly what is submitted. Checkpoints already there are not trained again.
set -euo pipefail
out=$1; shift
cks=()
for cfg in "$@"; do
  name=$(basename "$cfg" .yaml)
  dir=models/final/$name
  if ! ls "$dir"/*_foldall_*.pt >/dev/null 2>&1; then
    python -m src.train --fold all --config "$cfg" --out "$dir"
  fi
  cks+=("$(ls "$dir"/*_foldall_*.pt | head -1)")
done
python -m src.predict "${cks[@]}" --out "$out"
python scripts/check_submission.py "$out"
sha256sum "${cks[@]}"
