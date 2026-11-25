# Snap or Retake: a ConvNeXt that judges document photographs

My solution to the **Snap or Retake: Document Photo Usability** competition: one
number per phone photograph of a printed page, the share of its text an OCR
engine reads correctly. It started as the course's reference solution (lab 4's
SmallCNN, out-of-fold RMSE 0.194) and changed one validated step at a time;
`EXPERIMENTS.md` has every step, kept or not.

| RMSE | 4-fold CV by `group_strict` | public leaderboard | private leaderboard |
|---|---|---|---|
| the reference solution (lab 4's SmallCNN) | 0.194 | 0.216 | 0.210 |
| **this solution** (`submissions/solution2.csv`) | **0.116** | _to fill in after the upload_ | |
| the signature line | | | 0.157 |

The submission is the mean of three ConvNeXt-Tiny networks (steps 5c, 6 and 9
of `EXPERIMENTS.md`), each trained on all 1841 training photographs.

## What the model is

* **Input: the whole photograph as a grey 1024 × 768 portrait canvas.** Landscape
  photographs are turned a quarter (the labelling found each page by its corner
  markers, so orientation does not change the label), then everything is
  fitted with area averaging; nothing is cropped. `src/data.py`, `to_portrait`.
* **Network: ConvNeXt-Tiny with ImageNet weights** (torchvision,
  `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`), its classifier replaced by average
  and maximum pooling side by side and one output. The grey channel is
  repeated into the three the stem expects. `src/model.py`.
* **Training: AdamW at 1e-4 (the new head 10 ×), weight decay 0.05 on weights
  only, 10 % warm-up then cosine to zero, 12 epochs, batch 8, bfloat16, MSE on
  the sigmoid output.** The last epoch is kept. Augmentation changes only the
  geometry, never the quality the label measures: a mirror, a half turn, a
  shift of up to 16 px. `src/train.py`.
* **Pseudo-labelled test photographs.** The test pages are new layouts, phones
  and rooms. Each fold's network (step 6 of the log) labels the 1628 unlabelled
  test photographs, and the final networks train on the training photographs
  plus those. The rules allow this explicitly (practices/README.md, section 2:
  "pseudo-labelling"); it changes the weights, not how a photograph is
  predicted. `scripts/pseudo.py`.
* **Prediction: the mean over four views of the one photograph** (as is,
  mirrored, turned, flipped) and over the networks of the ensemble. Nothing
  about one test photograph influences another's prediction; no OCR, no
  metadata, no network connection. `src/predict.py`.

## Set it up

**Docker**, as in lab 3 (NVIDIA GPU: uncomment the `COMPOSE_FILE` line of your
operating system in `.env`):

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

**The data**, unpacked into `data/raw/` so that these four exist (nothing in
`data/` goes into git):

```
data/raw/train.csv                the training dataset: labels and grouping columns
data/raw/train/                   1841 training photographs
data/raw/test/                    1628 test photographs (the competition's Data tab)
data/raw/sample_submission.csv    the image_id of every test photograph
```

**Pretrained weights.** Training starts from torchvision's ImageNet weights,
which torchvision downloads into `.cache/torch/hub/checkpoints/` (the
container's `TORCH_HOME`) the first time. If the container cannot reach
download.pytorch.org (an antivirus that inspects TLS, for instance, makes the
download fail with `CERTIFICATE_VERIFY_FAILED`), download the file on the
host into that folder instead:

```powershell
New-Item -ItemType Directory -Force .cache\torch\hub\checkpoints | Out-Null
Invoke-WebRequest https://download.pytorch.org/models/convnext_tiny-983f1562.pth -OutFile .cache\torch\hub\checkpoints\convnext_tiny-983f1562.pth
```

Prediction needs no download: the trained checkpoints carry every weight.

**Weights & Biases**: `WANDB_MODE` in `.env` (`online`, `offline` or
`disabled`); the results never depend on it.

## Predict with the trained checkpoints

The three networks behind `submissions/solution2.csv`. ConvNeXt-Tiny has 28
million weights, so each file is 111 MB, over GitHub's 100 MB limit for a file
in a repository: they are downloadable from the link in the table. Put each
where its path says (`models/` is not in git).

| checkpoint | config | bytes | SHA-256 |
|---|---|---|---|
| `models/final/e06c_orient/convnext_tiny_1024x768_foldall_seed42.pt` | `configs/e06c_orient.yaml` | 111353234 | `c41f01c4934b3e7f12b29c7ddf4a452b65bcaef9563ca992887fdba8c3618222` |
| `models/final/e05c_convnext/convnext_tiny_1024x768_foldall_seed42.pt` | `configs/e05c_convnext.yaml` | 111353170 | `39fff184d94b8572ec9dfc3bac75a17b4feec28f22578ed350be954cfcbbd496` |
| `models/final/e09c_pseudo/convnext_tiny_1024x768_foldall_seed42.pt` | `configs/e09c_pseudo.yaml` | 111353298 | `ee94584dbef0c7f0e84bbb0a428c3ec0aaa8f64e45820712330486edcecfb822` |

Download: **<link to the three checkpoints, to be added>**

```bash
docker compose run --rm dev python -m src.prepare --config configs/e06c_orient.yaml   # the 1024 x 768 canvases
docker compose run --rm dev python -m src.predict     models/final/e06c_orient/convnext_tiny_1024x768_foldall_seed42.pt     models/final/e05c_convnext/convnext_tiny_1024x768_foldall_seed42.pt     models/final/e09c_pseudo/convnext_tiny_1024x768_foldall_seed42.pt     --out submissions/solution2.csv
docker compose run --rm dev python scripts/check_submission.py submissions/solution2.csv
```

Each checkpoint carries its config, so `src.predict` rebuilds the network, the
input and the test-time views from it. On the same GPU this writes the
uploaded file again, value for value.

## Train it again

Everything runs from the repository root, inside the container. On an RTX 3080
(10 GB) these commands take about an hour and a half, the final networks alone
about 45 minutes. Each step of `EXPERIMENTS.md` is reproduced by its own
config with `scripts/cv.sh` ([below](#validate-on-the-folds)).

```bash
# 1. the 1024 x 768 portrait canvases of every photograph, once (~5 min)
docker compose run --rm dev python -m src.prepare --config configs/e06c_orient.yaml

# 2. step 6 on the four folds: its fold networks label the test photographs (~35 min)
docker compose run --rm dev bash scripts/cv.sh configs/e06c_orient.yaml models/e06c_orient
docker compose run --rm dev python scripts/pseudo.py models/e06c_orient

# 3. the final networks on every training photograph, the submission, its check
docker compose run --rm dev bash scripts/final.sh submissions/solution2.csv     configs/e06c_orient.yaml configs/e05c_convnext.yaml configs/e09c_pseudo.yaml
```

`scripts/final.sh` trains each config with `--fold all` (the same 12 epochs as
the fold runs, so the fold scores measure what is submitted), predicts the test
photographs with all of them, checks the file with
`scripts/check_submission.py` and prints the checkpoints' SHA-256. Another GPU,
or the CPU, does the arithmetic in a slightly different order, so a retrained
network's predictions differ from mine in the third decimal.

## Validate on the folds

Every number in `EXPERIMENTS.md` is the out-of-fold RMSE of the four
`group_strict` folds (`assign_folds` in `src/data.py`: no page, layout or
photographer on both sides), `eval_ok` photographs only:

```bash
docker compose run --rm dev python scripts/sanity.py --config configs/<step>.yaml     # lab 4's checks, seconds
docker compose run --rm dev bash scripts/cv.sh configs/<step>.yaml models/<step>       # four fold runs, then the OOF RMSE
docker compose run --rm dev python scripts/oof.py models/<a> models/<b>                # an ensemble: the mean of their predictions
docker compose run --rm dev python scripts/reval.py models/<trained> configs/<new>.yaml models/<new>   # a prediction-only change
```

`scripts/run_queue.sh` runs several configs' fold runs one after another from
the host, and `scripts/probe.py` measures a backbone's speed and memory before
a run.

## What is in it

| file | what |
|---|---|
| `configs/reference.yaml` | the reference solution, step 0 |
| `configs/e*.yaml` | one config per step of `EXPERIMENTS.md`, each saying in its header what it changes and why |
| `src/config.py` | reads the config; the seed, the device, mixed precision |
| `src/data.py` | the tables, the folds, the reference's square letterbox and the portrait canvas, the augmentation, the auxiliary targets |
| `src/model.py` | SmallCNN, the torchvision backbones with their new head, loading a checkpoint |
| `src/loss.py` | the loss, and how the network's output becomes a prediction |
| `src/optim.py` | parameter groups (no decay on norms and biases, a faster head), the schedule, the weight average |
| `src/evaluate.py` | predictions with test-time views, and the RMSE |
| `src/prepare.py` | the resized copies of every photograph |
| `src/train.py` | one training run, on three folds or on all of them, optionally with pseudo-labelled test photographs |
| `src/predict.py` | one or more checkpoints in, a submission out |
| `src/tracking.py` | Weights & Biases logging |
| `scripts/cv.sh`, `scripts/oof.py`, `scripts/reval.py` | fold runs and their out-of-fold RMSE |
| `scripts/pseudo.py` | pseudo-labels for the test photographs |
| `scripts/final.sh` | the final networks and the submission |
| `scripts/sanity.py`, `scripts/check_submission.py`, `scripts/check_env.py`, `scripts/probe.py` | checks |
| `EXPERIMENTS.md` | the experiment log |

## What did not help

Recorded in `EXPERIMENTS.md` with their scores: 1536 × 1152 instead of 1024 ×
768 (with ResNet-18), a moving average of the weights, and the human ratings
of Practical 2 as a second target. EfficientNet-B2 and ResNet-34 improved on
ResNet-18 but not on ConvNeXt-Tiny, and EfficientNet-B2 did not improve an
ensemble with it either.
