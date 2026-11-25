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

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
