# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, my own run | | `configs/reference.yaml` | 0.1788 | 0.1758 | 0.2248 | 0.1825 | **0.1940** | yes |
| 1 | ResNet-18 with ImageNet weights instead of SmallCNN from scratch (lr 3e-4, head x10, batch 16) | 1841 photographs are too few to learn good filters from scratch; ImageNet edges and textures transfer (lecture 6) | `configs/e01_resnet18.yaml` | 0.1380 | 0.1348 | 0.1761 | 0.1366 | **0.1492** | yes |
| 2 | portrait 1024 x 768 canvas instead of the 768 px square: landscape photographs turned a quarter, nothing letterboxed | nine photographs in ten are 3:4 portraits, so the square wasted a quarter of its pixels; the page gets 4/3 the resolution in each direction | `configs/e02_portrait1024.yaml` | 0.1267 | 0.1309 | 0.1699 | 0.1436 | **0.1464** | yes |
| 3 | 1536 x 1152 instead of 1024 x 768 (batch 8 to fit) | the label is mostly fine blur on small type, which the downscale partly erases | `configs/e03_res1536.yaml` | 0.1340 | 0.1480 | 0.1759 | 0.1582 | 0.1571 | no |
| 4 | step 2, predicted as the mean of the photograph and its mirror image | the network was trained on mirrored photographs; the two views' errors partly cancel | `configs/e04_tta.yaml` | 0.1264 | 0.1303 | 0.1691 | 0.1408 | **0.1452** | yes |
| 5a | step 4 with ResNet-34 instead of ResNet-18 | a deeper network can combine more local evidence (blur, glare, creases) into one judgement | `configs/e05a_resnet34.yaml` | 0.1302 | 0.1368 | 0.1591 | 0.1363 | 0.1422 | no: 5b is better |
| 5b | step 4 with EfficientNet-B2 instead of ResNet-18 (gradient checkpointing, so that batch 16 fits) | a stronger ImageNet network at a similar cost; its depthwise convolutions and squeeze-excitation look at fine texture and at the whole page | `configs/e05b_effnetb2.yaml` | 0.1385 | 0.1259 | 0.1331 | 0.1226 | 0.1298 | no: 5c is better |
| 5c | step 4 with ConvNeXt-Tiny instead of ResNet-18 (LayerNorm, so batch 8 does not hurt; lr 1e-4, its usual fine-tuning rate) | a modern network whose large 7 x 7 depthwise kernels see blur and texture over a wider patch; LayerNorm makes the small batch that fits harmless | `configs/e05c_convnext.yaml` | 0.1296 | 0.1120 | 0.1207 | 0.1153 | **0.1195** | yes |
| 6 | step 5c with orientation invariance: training photographs also turned upside down half the time, prediction the mean of four views (as is, mirrored, turned, flipped) | the labelling found each page by its markers, so the label does not depend on orientation; four views average out more noise than two | `configs/e06c_orient.yaml` | 0.1280 | 0.1156 | 0.1183 | 0.1069 | **0.1165** | yes |
| 7 | step 6 with an exponential moving average of the weights (decay 0.998), validated and saved instead of the last weights | on 1400 photographs the weights still jump with every batch of 8; their average is a smoother point | `configs/e07c_ema.yaml` | 0.1282 | 0.1158 | 0.1183 | 0.1076 | 0.1168 | no: the cosine schedule already ends at a learning rate of 0, so the average is the last weights |
| 8 | step 6 with a second output trained on the human ratings (`mean_cal` of 669 photographs, mapped to [0, 1], weight 0.5) | a second, independent judgement of the same image quality, asking the shared features to explain both | `configs/e08c_aux.yaml` | 0.1272 | 0.1251 | 0.1331 | 0.1188 | 0.1261 | no: people and the OCR engine disagree on what matters (practices/README.md, section 6), and the second task pulls the features away from the engine's view |
| 9 | step 6 plus the 1628 test photographs, labelled by step 6's fold networks (pseudo-labelling) | the test pages are new layouts, phones and rooms; training on their pixels adapts the network to them | `configs/e09c_pseudo.yaml` | 0.1259 | 0.1168 | 0.1178 | 0.1115 | 0.1175 | no (on the folds; see the note below) |
| 10 | ensemble: the mean of steps 5c, 6 and 9, each trained on all the training photographs | networks with different augmentation and training data make partly independent errors | `configs/e05c_convnext.yaml` + `configs/e06c_orient.yaml` + `configs/e09c_pseudo.yaml` | 0.1257 | 0.1131 | 0.1164 | 0.1094 | **0.1157** | yes |

**Notes.**

* The chain of kept steps is 0 → 1 → 2 → 4 → 5c → 6 → 10: six changes, each
  lowering the out-of-fold RMSE of the one before, from 0.1940 to 0.1157.
  Steps 5a and 5b improved on step 4 too, but 5c improved more and the chain
  continues from it.
* Step 9 is not a step of the chain, but it is a member of the ensemble. On
  the folds, pseudo-labelling cannot show what it is for: it adapts the network
  to the *test* photographs, while the folds measure training photographs. The
  ensemble's own fold score (step 10) decides whether it may stay in it, and
  with it the ensemble scores 0.1157, without it 0.1161 (steps 5c + 6).
* Step 3 is ResNet-18 only: at 1536 px with batch 8 its receptive field covers
  less of the page and BatchNorm sees half the batch. Higher resolution was not
  tried again with ConvNeXt, which would need batch 4 at 1536 px on 10 GB.
* Ensembles that did not help (`scripts/oof.py`): step 6 + 5b (EfficientNet-B2)
  0.1171, step 6 + 9 + 8 0.1176, steps 6 + 5c + 9 + 8 0.1169.
* **How much is noise.** Step 6 trained again with seed 43
  (`configs/e06c_orient_s43.yaml`, not a step) scores 0.1199 instead of 0.1165.
  Differences of a few thousandths between two single runs (steps 2, 4 and 6)
  are within that noise; steps 1 and 5c are far outside it. Adding the seed-43
  network to the ensemble of step 10 gives 0.1159, no better than 0.1157.
* Times on an RTX 3080 (10 GB), four folds: ResNet-18 at 1024 px 13 min,
  EfficientNet-B2 40 min, ConvNeXt-Tiny 35 min, with pseudo-labels 60 min.

**Selected submission:** step 10, `submissions/solution2.csv`, public RMSE ____
(to fill in after the upload), checkpoints
`models/final/{e06c_orient,e05c_convnext,e09c_pseudo}/convnext_tiny_1024x768_foldall_seed42.pt`
(sizes, SHA-256 and the download link in README.md). Predicting again from the
three checkpoints writes the uploaded file value for value. A single-network
alternative is `submissions/e06c_single.csv` (step 6 trained on all photographs).
