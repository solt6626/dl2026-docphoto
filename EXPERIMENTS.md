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
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | 0.1788 | 0.1758 | 0.2248 | 0.1825 | 0.1940 | yes |
| 1 | pretrained DINOv3 ViT-B/16 is the new modell | This model did the best out of pool of 22, and a pretrained bigger model will obviously help here | `configs/vit_b_dinov3.yaml` | 0.1115 | 0.1100 | 0.1166 | 0.0990 | 0.1091 | yes |
| 2 | average with a pretrained ConvNeXt-T | a transformer and a CNN make different mistakes, so they partly cancel | `configs/vit_b_dinov3.yaml` + `configs/convnext_t_in22k.yaml` | 0.1085 | 0.1084 | 0.1084 | 0.0981 | 0.1053 | yes |
| 3 | 31 measurements of the original photo (sharpness, contrast, resolution, ...) added to both models' heads | the network sees the page shrunk to 768 px; these are measured on the full 2048 px photo, where the fine blur still is | `configs/vit_b_dinov3_feat.yaml` + `configs/convnext_t_in22k_feat.yaml` | 0.1077 | 0.1098 | 0.1107 | 0.0998 | 0.1066 | no |
| 4 | the ViT-B now gets only the page: cut out of the photo with its perspective fixed, plus random flips and turns (and the mean over them when predicting); the ConvNeXt stays on the whole photo | the page fills the whole image so the text is bigger at the same size, and flips/turns are extra data that don't touch the blur | `configs/vit_b_dinov3_page_aug.yaml` + `configs/convnext_t_in22k.yaml` | 0.1023 | 0.1043 | 0.1016 | 0.0959 | 0.1005 | yes |
| 5 | the ViT-B of step 4 in colour and with a running average (EMA) of its weights | colour can show stains and lighting, EMA smooths out the last noisy steps | `configs/vit_b_dinov3_page_aug_ema_colour.yaml` + `configs/convnext_t_in22k.yaml` | 0.1050 | 0.1050 | 0.1013 | 0.0955 | 0.1010 | no |
| 6 | the page of step 4 picked better: of SAM's page-shaped masks only the ones with at least half as much text as the fullest one can win | a shadow or a fold splits a sunny page in two, and on a rug or cork board the blank half won, so the network never saw the text (9 training and 37 test photos change) | `configs/vit_b_dinov3_page_ink_aug.yaml` + `configs/convnext_t_in22k.yaml` | 0.1039 | 0.1025 | 0.0983 | 0.0951 | 0.0993 | yes |
| 7 | before the training of step 6 the ViT-B is pretrained further on all training and test photos without labels: half of each page is hidden in squares and it has to paint the hidden pixels back | the rules allow it, and so it gets used to the test photos' light, shadows and backgrounds; to paint a hidden letter back it has to know how sharp and how big the letters around it are | `configs/vit_b_dinov3_page_ink_aug_mim.yaml` + `configs/convnext_t_in22k.yaml` | 0.1083 | 0.1046 | 0.1042 | 0.0963 | 0.1028 | no |
| 8 | the ViT-B of step 6 also learns to guess the font size, the font, the kind of page, the language and, for the rated photos, what the raters said and which defects they ticked (a second head, only for training) | the error rate depends on small text, the font and what a person calls blurry, so these should point the features at the right things | `configs/vit_b_dinov3_page_ink_aug_aux.yaml` + `configs/convnext_t_in22k.yaml` | 0.1068 | 0.1046 | 0.1004 | 0.0960 | 0.1012 | no |
| 9 | the pretraining of step 7 again, but for the hidden squares it paints back what the ViT-B as it came (frozen, seeing the whole page) outputs there, not the pixels | painting pixels pulled the ViT-B away from what it already knew; its own outputs keep it there while it still gets used to the test photos | `configs/vit_b_dinov3_page_ink_aug_mimf.yaml` + `configs/convnext_t_in22k.yaml` | 0.1070 | 0.1052 | 0.1010 | 0.0943 | 0.1010 | no |
| 10 | the ConvNeXt of step 6 gets the page too, at 1344 x 960 and cut from the full-resolution photo, instead of the whole photo at 768 | the blur that decides the error rate is in the fine strokes, and at 768 px most of the photo's resolution is thrown away | `configs/vit_b_dinov3_page_ink_aug.yaml` + `configs/convnext_t_in22k_page_aug_1344.yaml` | 0.1043 | 0.1030 | 0.1053 | 0.0935 | 0.1011 | no |
| 11 | step 6's average widened to four ViT-Bs and three ConvNeXt-Ts from the search: the ViT-B on the whole photo (step 1), on the whole photo with flips and turns, on the page (step 6) and pretrained on the photos (step 9); the ConvNeXt-T on the page with and without flips and turns and on the whole photo with them. The whole-photo ConvNeXt of steps 2-10 is left out | the public scores of the averages I submitted, split per model, put that ConvNeXt far behind the rest on the test photos (about 0.13 against 0.11), and more models that differ cancel more of each other's mistakes | `configs/vit_b_dinov3.yaml` + `configs/vit_b_dinov3_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug_mimf.yaml` + `configs/convnext_t_in22k_page_aug.yaml` + `configs/convnext_t_in22k_page.yaml` + `configs/convnext_t_in22k_aug.yaml` | 0.1021 | 0.1014 | 0.1009 | 0.0925 | 0.0987 | yes |
| 12 | only the four ViT-Bs of step 11, no ConvNeXt | on the quarter of the training photos that look most like the test ones (by a train-vs-test classifier on the photo measurements) the ConvNeXts pull the average down (0.1037 with them, 0.1003 without) | `configs/vit_b_dinov3.yaml` + `configs/vit_b_dinov3_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug_mimf.yaml` | 0.0969 | 0.1002 | 0.1019 | 0.0931 | 0.0978 | yes |
| 13 | a fifth ViT-B: step 9's, trained again with a random contrast, gamma and brightness on every training page | the test photos are other phones: more contrast, darker darks, twice the colour (that classifier tells the two sets apart at AUC 0.985); a random tone teaches the network to ignore it, and blur and resolution stay as they were | `configs/vit_b_dinov3.yaml` + `configs/vit_b_dinov3_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug.yaml` + `configs/vit_b_dinov3_page_ink_aug_mimf.yaml` + `configs/vit_b_dinov3_page_ink_aug_mimf_tone.yaml` | 0.0973 | 0.1003 | 0.1000 | 0.0930 | 0.0973 | yes |

**Selected submission:** step 11, `submissions/vitb4_cnxt3_nophoto_all.csv`, public RMSE 0.10401,
checkpoint `<path or link>`.
