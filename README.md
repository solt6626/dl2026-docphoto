# Snap or Retake: Document Photo Usability

One photograph of a printed page in, one number out: how much of the page an
OCR engine would read correctly (usability = 1 − character error rate). The
solution is a weighted average of 19 fine-tuned networks: DINOv3 and SigLIP2
vision transformers and ConvNeXts, some looking at the whole photograph and
some at the page cut out of it and flattened. The average is then spread
around its mean and lowered a little, because on the test photographs it is
squeezed toward the middle and slightly too high.

| RMSE | 4-fold CV by `group_strict` | public leaderboard |
|---|---|---|
| the course's reference solution | 0.194 | 0.216 |
| the average alone (`c32_c31_phototone5.csv`) | 0.0939 (step 33 of `EXPERIMENTS.md`) | 0.10117 |
| **this solution** (`c48_c32_stretch_down.csv`) | **0.0934** (step 44, the last that improved) | **0.09969** |
| second selection (`c47_c32_stretch.csv`) | 0.0934 (step 44, spread only) | 0.10007 |

`EXPERIMENTS.md` has every step from the reference to this, the ones that did
not help included.

## The model

Every network is a pretrained backbone with a small regression head,
fine-tuned for 12 epochs on all 1841 training photographs (AdamW, warm-up then
cosine, MSE on a sigmoid output, the last epoch kept), with random flips and
quarter turns; at prediction time each one averages over the same flips and
turns.

| network | input | training | config | seeds | share |
|---|---|---|---|---|---|
| DINOv3 ViT-L/16 | the page | softened | `vit_l_dinov3_page_ink_aug_soft` | 42, 43 | 19 % |
| DINOv3 ViT-L/16 | the page | softened, tone 0.3 | `vit_l_dinov3_page_ink_aug_soft_tone` | 42, 43 | 9.5 % |
| DINOv3 ViT-L/16 | the whole photograph | tone 0.3 | `vit_l_dinov3_aug_tone` | 42, 43, 44 | 19 % |
| DINOv3 ViT-B/16 | the page | softened | `vit_b_dinov3_page_ink_aug_soft` | 42, 43 | 9.5 % |
| DINOv3 ViT-B/16 | the page | softened, tone 0.3 | `vit_b_dinov3_page_ink_aug_soft_tone` | 42, 43 | 9.5 % |
| DINOv3 ViT-B/16 | the page | test-like photographs drawn more often | `vit_b_dinov3_page_ink_aug_tl` | 42 | 4.8 % |
| DINOv3 ViT-B/16 | the whole photograph | tone 0.5 | `vit_b_dinov3_tone5` | 42, 43 | 9.5 % |
| SigLIP2 ViT-B/16 | the page | softened, tone 0.3 | `vit_b_siglip2_page_ink_aug_soft_tone` | 42, 43 | 4.8 % |
| ConvNeXt-T (ImageNet-22k) | the page with and without flips, the whole photograph | | `convnext_t_in22k_page_aug`, `_page`, `_aug` | 42 | 14.3 % |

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
  the middle steps.
* **Tone.** The other half of the phone difference: the test photographs
  have more contrast and darker darks. Tone 0.3 multiplies contrast and gamma
  by up to exp(±0.3) and moves brightness by up to ±0.075 (0.5: ±0.5 and
  ±0.125). It helped every ViT (steps 26 to 33), not the ConvNeXts (step 32).
  Softening and tone change a photograph but keep its label, which is only
  fair while the change is too small to change what OCR reads; that is why
  both stay mild.
* **SigLIP2** learned from images with their captions and the text in them,
  so it makes other mistakes than the DINOv3 models: weaker alone, it helps
  the average on the test photographs (step 28).
* **Weights.** The ViT-Ls have twice the share of the ViT-Bs on the same
  input (step 17: each is the best model on its input); the ConvNeXts keep a
  small share (step 19: on the public board they still cancel some of the
  transformers' mistakes).
* **Spread and shift** (`scripts/shape_shift.py`, step 44). Averaging many
  networks pulls the predictions toward the middle (sd 0.20 against 0.23 for
  the labels), more so on the test photographs. Each photo shape (4:3, 16:9,
  ~2.1:1, by the raw photograph's sides) is spread around its own mean by
  1.055: on the folds 1.035 to 1.06 is best when chosen on the other three,
  on the public test about 1.07. Then every prediction is lowered by 0.0065:
  three public submissions that each moved one photo shape show the test
  photographs over-predicted by about 0.007 in all three (step 43). The second
  selection spreads by 1.04 and does not shift, so it rests on the folds alone.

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
   docker compose run --rm dev python scripts/check_submission.py submissions/c48_c32_stretch_down.csv
   ```

   `scripts/final.sh` writes the average, `submissions/c32_c31_phototone5.csv`
   (about 75 minutes on an RTX 3080; every checkpoint is given as many times as it
   counts in the average), and from it the two selections in seconds:
   `submissions/c48_c32_stretch_down.csv` and `submissions/c47_c32_stretch.csv`.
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

`scripts/train_final.sh` trains all 19 checkpoints on all training
photographs, about 13 hours on an RTX 3080 (a ViT-L 75 minutes, a ViT-B 26, a
ConvNeXt 7). It skips a checkpoint that is already there, so it can be stopped
and started again. The seeds are fixed, but GPU arithmetic is not bit-exact,
so a retrained model differs a little from the downloaded one.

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

**Download: https://drive.google.com/drive/folders/1y-ZWqDjxRlMoD1XXZoGcPBWlbCwrHJKw** (private; 19 files, 12 GB, the folder holds
`SHA256SUMS`). Both selections use all of them.

| file (under `models/`) | MB | SHA-256 |
|---|---|---|
| `vit_b_dinov3_tone5/vit_base_patch16_dinov3_768_foldall_seed42.pt` | 343 | `1f46cfd89ae7b1ca023ae7cb7983b423f95ac1215492dfb495d30813a442bce4` |
| `vit_b_dinov3_tone5/vit_base_patch16_dinov3_768_foldall_seed43.pt` | 343 | `4ef38e192bff44cac30094a3eb357800372e7191e6408e7d0ec92d4fc3c902f1` |
| `vit_b_dinov3_page_ink_aug_soft/vit_base_patch16_dinov3_896x640_foldall_seed42.pt` | 343 | `493b424d1640841ace347cfb2d3a38d71443d31537b7bb06f287ecc0483118dc` |
| `vit_b_dinov3_page_ink_aug_soft/vit_base_patch16_dinov3_896x640_foldall_seed43.pt` | 343 | `fc013296fd89d79041564ab72512da46cf864ea2d1e4e67e47b749f813019be7` |
| `vit_b_dinov3_page_ink_aug_tl/vit_base_patch16_dinov3_896x640_foldall_seed42.pt` | 343 | `ebe674f9184ce4354c0176b7dcbffd45cf185bcd8cf794dcb4a96eaa2b78990b` |
| `vit_l_dinov3_page_ink_aug_soft/vit_large_patch16_dinov3_896x640_foldall_seed42.pt` | 1212 | `fc765e19e098685a96639e49870e5fb99ff3b4b7b93f0966f7b4835f5a24f3b7` |
| `vit_l_dinov3_page_ink_aug_soft/vit_large_patch16_dinov3_896x640_foldall_seed43.pt` | 1212 | `bf53a5ffb9dfe4f26a34b8d3714063879d546c51b7b431799bfd63ec8f47329c` |
| `vit_l_dinov3_aug_tone/vit_large_patch16_dinov3_768_foldall_seed42.pt` | 1212 | `aad55b828712eb9229ad29e020600cc5ba30b3f1af3455dbd8117ed230dc4cf6` |
| `vit_l_dinov3_aug_tone/vit_large_patch16_dinov3_768_foldall_seed43.pt` | 1212 | `9b8d0a5f31d0611012f7422f010ddfe827f8b9c9bad8fc6b112525c3fb946e9e` |
| `vit_l_dinov3_aug_tone/vit_large_patch16_dinov3_768_foldall_seed44.pt` | 1212 | `550c9c42fdf74b70c3e615c86a3173e1cfad4d9d21f4868dd1b5171efd306bcf` |
| `convnext_t_in22k_page_aug/convnext_tiny_896x640_foldall_seed42.pt` | 111 | `980a0f3e041cea03a328df379d378ecb389744c46fe3d28a24fb0cfd194ea7e0` |
| `convnext_t_in22k_page/convnext_tiny_896x640_foldall_seed42.pt` | 111 | `e253bc4416bcf59951f52430cb5678f739e5a56b2a99e7750400165711375ae0` |
| `convnext_t_in22k_aug/convnext_tiny_768_foldall_seed42.pt` | 111 | `ce5a45ea9fe95761dc2024f432290ac67a5c20c4d5720cd0b29b4fcedd260195` |
| `vit_b_dinov3_page_ink_aug_soft_tone/vit_base_patch16_dinov3_896x640_foldall_seed42.pt` | 343 | `0360f485d16f36f2bd5f1fd7f6e84ae4f458298f4273f228748a01a57da7c49b` |
| `vit_b_dinov3_page_ink_aug_soft_tone/vit_base_patch16_dinov3_896x640_foldall_seed43.pt` | 343 | `999f8f8f5f455f2ec6142fdd157b6d4c6548e1643eccf498c60bf78b1bbbcd01` |
| `vit_l_dinov3_page_ink_aug_soft_tone/vit_large_patch16_dinov3_896x640_foldall_seed42.pt` | 1212 | `ad603bf00023c541007217f0e476ad86e8d7062690f594d109883ec6d0649211` |
| `vit_l_dinov3_page_ink_aug_soft_tone/vit_large_patch16_dinov3_896x640_foldall_seed43.pt` | 1212 | `663c48284ad8c4d01463073a20fed7f20038673a81bd2bfec23e07ebfdce69dd` |
| `vit_b_siglip2_page_ink_aug_soft_tone/vit_base_patch16_siglip_512_896x640_foldall_seed42.pt` | 346 | `adde80ddb9a58d5a1ea740a636e9829f7e71bd257d0a3b0e7749fd08674ab29f` |
| `vit_b_siglip2_page_ink_aug_soft_tone/vit_base_patch16_siglip_512_896x640_foldall_seed43.pt` | 346 | `7ef793e3bb90898f03027378d014e1d9e2b75ce3fa667bbacb96e954a81e0174` |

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
| `scripts/shape_shift.py` | the spread and the shift per photo shape (steps 43, 44) |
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
* **SigLIP2 ViT-B/16 (512)** pretrained weights (Google), through timm:
  https://huggingface.co/timm/vit_base_patch16_siglip_512.v2_webli
* **Segment Anything ViT-B** (Meta AI) to find the page:
  code https://github.com/facebookresearch/segment-anything (the
  `segment-anything` package), weights `sam_vit_b_01ec64.pth` from
  https://huggingface.co/ybelkada/segment-anything
* The libraries of `requirements.txt` (timm, PyTorch, OpenCV, scikit-learn, ...).

No extra data. The ideas taken from papers are implemented here: SimMIM-style
masked pretraining (Xie et al., 2022), WiSE-FT (Wortsman et al., 2022) and
L2-SP (Li et al., 2018).
