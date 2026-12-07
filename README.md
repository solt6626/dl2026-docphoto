# Snap or Retake: Document Photo Usability

One photograph of a printed page in, one number out: how much of the page an
OCR engine would read correctly (usability = 1 − character error rate). The
solution is a weighted average of 13 fine-tuned networks: DINOv3 vision
transformers and ConvNeXts, some looking at the whole photograph and some at
the page cut out of it and flattened.

| RMSE | 4-fold CV by `group_strict` | public leaderboard |
|---|---|---|
| the course's reference solution | 0.194 | 0.216 |
| **this solution** (`c4_c2_lsoft.csv`) | **0.0947** (step 24 of `EXPERIMENTS.md`, the last that improved) | **0.10230** |
| second selection (`c2_f3_soft2seeds_tl.csv`) | 0.0947 (step 24) | 0.10235 |

`EXPERIMENTS.md` has every step from the reference to this, the ones that did
not help included.

## The model

Every network is a pretrained backbone with a small regression head,
fine-tuned for 12 epochs on all 1841 training photographs (AdamW, warm-up then
cosine, MSE on a sigmoid output, the last epoch kept), with random flips and
quarter turns; at prediction time each one averages over the same flips and
turns. The two submissions differ only in the page ViT-L.

| network | input | config | seeds | share |
|---|---|---|---|---|
| DINOv3 ViT-L/16 | the page, training pages softened | `vit_l_dinov3_page_ink_aug_soft` | 42, 43 | 25 % |
| DINOv3 ViT-L/16 | the whole photograph | `vit_l_dinov3_aug` | 42, 43, 44 | 25 % |
| DINOv3 ViT-B/16 | the page, training pages softened | `vit_b_dinov3_page_ink_aug_soft` | 42, 43 | 12.5 % |
| DINOv3 ViT-B/16 | the page, test-like photographs drawn more often | `vit_b_dinov3_page_ink_aug_tl` | 42 | 6.25 % |
| DINOv3 ViT-B/16 | the whole photograph | `vit_b_dinov3` | 42, 43 | 12.5 % |
| ConvNeXt-T (ImageNet-22k) | the page with and without flips, the whole photograph | `convnext_t_in22k_page_aug`, `_page`, `_aug` | 42 | 18.75 % |

In `c2_f3_soft2seeds_tl.csv` the first row is the plain page ViT-L
(`vit_l_dinov3_page_ink_aug`, seeds 42, 43, 44) instead.

* **The page.** Segment Anything finds the sheet in the photograph, and the
  page is warped out of the original at its own resolution, square on, and
  shown at 896 × 640 px (`src/page.py`, `src/pages.py`). The text is larger
  than in the whole photograph at the same input size, and the label is about
  the page alone.
* **The whole photograph**, letterboxed to 768 × 768 px, is the second view:
  when the page cut misses text or a shadow, the average still has it.
* **Softening.** The test photographs come from other phones. Measured at full
  resolution, they keep about half the fine detail of the training ones at the
  same quality, and in training fine detail goes with a high label, so a
  network rates the test photographs too low. A random blur (sigma up to
  0.7 px) on every training page teaches it to look past that. Out of fold
  this changes nothing; on the leaderboard it was the largest single gain of
  the last steps.
* **Weights.** The ViT-Ls have twice the share of the ViT-Bs on the same
  input (step 17: each is the best model on its input); the ConvNeXts keep a
  small share (step 19: on the public board they still cancel some of the
  transformers' mistakes).

## Set it up

Docker, as in lab 3. From the repository root:

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

**GPU.** Uncomment the `COMPOSE_FILE` line for your operating system in
`.env`; `check_env.py` then prints the card's name. Training needs a card with
10 GB (RTX 3080: the ViT-Ls use gradient checkpointing at batch 8);
predicting works on smaller ones.

**Weights & Biases.** Every training run logs to the project `snap-or-retake`.
Put a key from https://wandb.ai/authorize after `WANDB_API_KEY=` in `.env`, or
set `WANDB_MODE=disabled` there. Logging never changes a result.

**Network.** The first run of `src.pages` and of each training config
downloads pretrained weights from the Hugging Face hub (see *External
resources*) into `.cache/` in the repository. Prediction from the checkpoints
downloads nothing.

## The data

Nothing in `data/` goes into git. Put these into `data/raw/`:

```
data/raw/train.csv                the labels and the grouping columns
data/raw/train/                   1841 training photographs
data/raw/test/                    1628 test photographs
data/raw/sample_submission.csv    the image_id of every test photograph
```

`train.csv` and `train/` come from the course's training dataset, `test/` and
`sample_submission.csv` from the competition's *Data* tab. Step 8 of the
experiment log also reads `train_consensus.csv` from the training dataset.

Then resize every photograph once, and cut out the pages (both for training
and test photographs; about 3 minutes, then 12 for each page cut, on a GPU).
There are two page cuts. The page ViTs read `data/work/page_ink`, where SAM's
masks with less than half the ink of the inkiest one are dropped first, so a
fold or a shadow cannot cut the text off. The page ConvNeXts read the older
`data/work/page`, without that rule:

```bash
docker compose run --rm dev python -m src.prepare
docker compose run --rm dev python -m src.pages --config configs/vit_b_dinov3_page_ink_aug.yaml
docker compose run --rm dev python -m src.pages --config configs/convnext_t_in22k_page.yaml
```

## Reproduce the selected submissions

1. Download the checkpoints (section *Checkpoints*) into the repository, so
   that they sit at `models/<config name>/<file>.pt`, as in the table there.
   Check them with `sha256sum -c SHA256SUMS` from the download folder.
2. Prepare the data as above.
3. Predict:

   ```bash
   docker compose run --rm dev bash scripts/final.sh
   docker compose run --rm dev python scripts/check_submission.py submissions/c4_c2_lsoft.csv
   ```

   `scripts/final.sh` writes `submissions/c4_c2_lsoft.csv` and
   `submissions/c2_f3_soft2seeds_tl.csv`, about an hour each on an RTX
   3080. Every checkpoint is given as many times as it counts in the average.
   Another GPU does the arithmetic in a slightly different order, so expect
   differences in the fifth decimal.

## Train it again

The same data preparation, plus the train-vs-test classifier that the test-like
ViT-B draws its photographs by (no label is used, only which set a photograph
is in):

```bash
docker compose run --rm dev python -m src.testlike --config configs/vit_b_dinov3_feat.yaml
docker compose run --rm dev bash scripts/train_final.sh
docker compose run --rm dev bash scripts/final.sh
```

`scripts/train_final.sh` trains all 16 checkpoints of both submissions on all
training photographs, about 13 hours on an RTX 3080 (a ViT-L 75 minutes, a
ViT-B 26, a ConvNeXt 7). It skips a checkpoint that is already there, so it can
be stopped and started again. The seeds are fixed, but GPU arithmetic is not
bit-exact, so a retrained model differs a little from the downloaded one.

## Check a step of the experiment log

Every row of `EXPERIMENTS.md` names its configs. Train the four folds of a
config, then score them, alone or as the step's weighted average:

```bash
for k in 0 1 2 3; do
  docker compose run --rm dev python -m src.train --fold $k --config configs/vit_b_dinov3_page_ink_aug_soft.yaml --out models/vit_b_dinov3_page_ink_aug_soft
done
python scripts/oof.py models/vit_b_dinov3_page_ink_aug_soft
python scripts/oof.py models/vit_b_dinov3:6 models/vit_b_dinov3_page_ink_aug_soft:6 models/vit_l_dinov3_page_ink_aug:12 \
  models/vit_l_dinov3_aug:12 models/convnext_t_in22k_page_aug:1 models/convnext_t_in22k_page:1 models/convnext_t_in22k_aug:1
```

The last line is step 24 (0.0947). A few configs need something first:
a config with `model.init` (steps 7, 9, 13, 14) needs
`python -m src.pretrain --config <config>` (the config whose name the
`init` path carries); a config whose `data.work` folder is not written yet
(step 10: a 2048 px page cache) needs
`python -m src.pages --config <that config>`.

Before training a changed config, `python scripts/sanity.py --config <config>`
runs lab 4's checks (one forward pass, the starting loss, overfitting one
batch, the same seed twice) in seconds.

## Checkpoints

**Download: `<link>`** (private; 16 files, 11 GB, the folder holds
`SHA256SUMS`). `c4_c2_lsoft.csv` uses the first 13, `c2_f3_soft2seeds_tl.csv`
all but the two softened page ViT-Ls.

| file (under `models/`) | MB | SHA-256 |
|---|---|---|
| `vit_l_dinov3_page_ink_aug_soft/vit_large_patch16_dinov3_896x640_foldall_seed42.pt` | 1212 | `fc765e19e098685a96639e49870e5fb99ff3b4b7b93f0966f7b4835f5a24f3b7` |
| `vit_l_dinov3_page_ink_aug_soft/vit_large_patch16_dinov3_896x640_foldall_seed43.pt` | 1212 | `bf53a5ffb9dfe4f26a34b8d3714063879d546c51b7b431799bfd63ec8f47329c` |
| `vit_l_dinov3_aug/vit_large_patch16_dinov3_768_foldall_seed42.pt` | 1212 | `4895cc0ff1dbc5a0597d22c5577e506197c9553fbccb06e678e8bfd095dacac6` |
| `vit_l_dinov3_aug/vit_large_patch16_dinov3_768_foldall_seed43.pt` | 1212 | `aa6cd73ee0014492aef7ac4f55e32317311a6fc3675c55cf08bfd84a6343fa4f` |
| `vit_l_dinov3_aug/vit_large_patch16_dinov3_768_foldall_seed44.pt` | 1212 | `c685db77f443fac0f461c675ca8ad20c04729d6527a66381fd0cbf0b29366196` |
| `vit_b_dinov3_page_ink_aug_soft/vit_base_patch16_dinov3_896x640_foldall_seed42.pt` | 343 | `493b424d1640841ace347cfb2d3a38d71443d31537b7bb06f287ecc0483118dc` |
| `vit_b_dinov3_page_ink_aug_soft/vit_base_patch16_dinov3_896x640_foldall_seed43.pt` | 343 | `fc013296fd89d79041564ab72512da46cf864ea2d1e4e67e47b749f813019be7` |
| `vit_b_dinov3_page_ink_aug_tl/vit_base_patch16_dinov3_896x640_foldall_seed42.pt` | 343 | `ebe674f9184ce4354c0176b7dcbffd45cf185bcd8cf794dcb4a96eaa2b78990b` |
| `vit_b_dinov3/vit_base_patch16_dinov3_768_foldall_seed42.pt` | 343 | `d7e86306f98a17128c63636cd5548387d310aabe8c05ae725f6dc824a341d52b` |
| `vit_b_dinov3/vit_base_patch16_dinov3_768_foldall_seed43.pt` | 343 | `8699509f0f91022524922ecb706c92f6bce62173612c3d06b971e18ed650243a` |
| `convnext_t_in22k_page_aug/convnext_tiny_896x640_foldall_seed42.pt` | 111 | `980a0f3e041cea03a328df379d378ecb389744c46fe3d28a24fb0cfd194ea7e0` |
| `convnext_t_in22k_page/convnext_tiny_896x640_foldall_seed42.pt` | 111 | `e253bc4416bcf59951f52430cb5678f739e5a56b2a99e7750400165711375ae0` |
| `convnext_t_in22k_aug/convnext_tiny_768_foldall_seed42.pt` | 111 | `ce5a45ea9fe95761dc2024f432290ac67a5c20c4d5720cd0b29b4fcedd260195` |
| `vit_l_dinov3_page_ink_aug/vit_large_patch16_dinov3_896x640_foldall_seed42.pt` | 1212 | `821804a1f209de46f9896abb5d00cafb94a536ad18e530372000d4fff4f0b5f2` |
| `vit_l_dinov3_page_ink_aug/vit_large_patch16_dinov3_896x640_foldall_seed43.pt` | 1212 | `115c06ddf97fbcdf153f5cb5d716f0de2b29777ffda2e7d59ed2a7a6a69235b0` |
| `vit_l_dinov3_page_ink_aug/vit_large_patch16_dinov3_896x640_foldall_seed44.pt` | 1212 | `f42f522416e3aa33b8d6e668472a129890e056746db11d3f94b0c643ab0aec40` |

Each checkpoint holds its config, so `src.predict` rebuilds the network and the
input size from the file alone.

## What is in it

| file | what |
|---|---|
| `configs/` | one config per network of the experiment log; `reference.yaml` is the course's reference |
| `src/config.py` | reads a config; the seed, the device, mixed precision |
| `src/data.py` | the tables, the folds, the letterbox, the augmentation (flips, turns, tone, softening): everything that touches pixels |
| `src/prepare.py` | resizes every photograph once to 1024 px on the long side, and measures it |
| `src/features.py` | 31 measurements of each original photograph (sharpness, contrast, size, ...): step 3 and the train-vs-test classifier |
| `src/page.py`, `src/pages.py` | finds the page with Segment Anything and writes it flattened |
| `src/model.py` | the networks (timm backbones with a regression head), and loading a checkpoint |
| `src/loss.py` | the loss, and how the output becomes a prediction |
| `src/optim.py` | parameter groups, layer-wise learning-rate decay (step 21), the pull towards the pretrained weights (step 22), the schedule |
| `src/train.py` | one training run, on three folds or on all photographs |
| `src/evaluate.py` | predictions for a set of photographs (with the flips and turns), and the RMSE |
| `src/predict.py` | checkpoints in, a submission out; a checkpoint given n times counts n times |
| `src/testlike.py` | how much each training photograph looks like the test ones (step 23) |
| `src/pretrain.py` | pretraining on the photographs without labels (steps 7, 9, 13, 14) |
| `src/targets.py` | the second training targets of step 8 |
| `src/wise.py` | a checkpoint blended with its pretrained weights (step 20) |
| `src/tracking.py` | the Weights & Biases logging |
| `scripts/final.sh` | the two selected submissions from the checkpoints |
| `scripts/train_final.sh` | trains those checkpoints again |
| `scripts/oof.py` | the out-of-fold RMSE of a model or a weighted average |
| `scripts/pagetype_features.py`, `scripts/pagetype.py` | the average's weights chosen per page type (step 27) |
| `scripts/sanity.py`, `check_submission.py`, `check_env.py` | the checks before training, of a submission, of the container |
| `EXPERIMENTS.md` | the experiment log |
| `Dockerfile`, `docker-compose*.yml`, `requirements.txt` | the environment of lab 3 |

## External resources

Beyond what the course provided (the training set, the test photographs, the
reference solution):

* **DINOv3 ViT-B/16 and ViT-L/16** pretrained weights (Meta AI), through timm:
  https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m,
  https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m
* **ConvNeXt-T, ImageNet-22k then 1k** pretrained weights, through timm:
  https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k
* **Segment Anything ViT-B** (Meta AI) to find the page:
  code https://github.com/facebookresearch/segment-anything (the
  `segment-anything` package), weights `sam_vit_b_01ec64.pth` from
  https://huggingface.co/ybelkada/segment-anything
* The libraries of `requirements.txt` (timm, PyTorch, OpenCV, scikit-learn, ...).

No extra data. The ideas taken from papers are implemented here: SimMIM-style
masked pretraining (Xie et al., 2022), WiSE-FT (Wortsman et al., 2022) and
L2-SP (Li et al., 2018).
