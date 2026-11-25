#!/usr/bin/env bash
# Host-side helper: run experiments one after another in the container.
#   bash scripts/run_queue.sh e01_resnet18 e02_portrait1024 ...
# Each name needs configs/<name>.yaml; output goes to models/<name>/ and models/<name>.log.
for name in "$@"; do
  docker compose run --rm -T -e WANDB_MODE=offline dev bash scripts/cv.sh "configs/$name.yaml" "models/$name" > "models/$name.log" 2>&1
  echo "EXIT $?" >> "models/$name.log"
  grep -E "^OOF|EXIT" "models/$name.log" | tail -2
done
