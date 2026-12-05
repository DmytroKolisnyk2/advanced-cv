# AI401 Assignment 4: multiple instance learning for CAMELYON-16 whole-slide images

Slide-level metastasis detection in sentinel lymph nodes from frozen patch features (256 px at 20×) of two
encoders, an ImageNet ResNet-50 truncated after layer 3 and the pathology foundation model UNI. Pooling baselines,
five MIL aggregators and ASMIL are compared under one validation protocol; attention is checked against the
pathologists' tumour annotations on a few original slides; a MIL modification is proposed, motivated by the failure
modes we found, and ablated component by component.

<!-- SUMMARY -->

## Contents

1. [Data, rules and what we downloaded](#1-data-rules-and-what-we-downloaded)
2. [EDA](#2-eda)
3. [Validation protocol and metrics](#3-validation-protocol-and-metrics)
4. [Methods](#4-methods)
5. [Task 2 results: baselines and MIL methods](#5-task-2-results-baselines-and-mil-methods)
6. [Deeper analysis](#6-deeper-analysis)
7. [Validation vs leaderboard](#7-validation-vs-leaderboard)
8. [Task 3: our modification](#8-task-3-our-modification)
9. [Conclusions](#9-conclusions)
10. [Failed ideas and surprises](#10-failed-ideas-and-surprises)
11. [Reproduction](#11-reproduction)

Hypotheses were written down and committed before the experiments that test them: [HYPOTHESES.md](HYPOTHESES.md).

## 1. Data, rules and what we downloaded

**Competition data** (Kaggle, `multi-instance-learning-on-camelyon-16`): 270 training slides with labels
(111 tumour, 159 normal) and 129 test slides (38 public, 91 private), each a bag of patch features in
`features_resnet50.h5` and `features_uni.h5`: `features` (N × 1024, float16), `coords` (level-0 top-left corners)
and the attribute `patch_size_level0` (256 px at 0.5 µm/px expressed in level-0 pixels). Bags have 118 to 34 960
patches. `center` is given for every slide.

**Original slides for the EDA** (public AWS copy of CAMELYON-16). Only five *training* images were downloaded:
`tumor_091`, `tumor_084`, `tumor_065`, `normal_108`, `normal_042` (the smallest files, both hospitals), and the
three tumour annotations by exact file name. We listed only `images/tumor_*` and `images/normal_*`; the
`annotations/` folder, the `testing` images, the reference CSV and `checksums.md5` were never listed or downloaded.
These slides are used for understanding only: they are never matched to competition slides, and nothing extracted
from them is used to train or select a submission model. The only metadata of the competition we analysed beyond
`train.csv`/`test.csv` is what the HDF5 files contain (patch side, coordinates, bag size).

## 2. EDA

### 2.1 Original slides: the preprocessing pipeline, reproduced

`src/camil/wsi.py`, `scripts/eda_slides.py`.

1. **Tissue segmentation** on a 1/64 thumbnail: Otsu threshold on the median-filtered HSV saturation (tissue is
   stained, glass is white), closing, removal of components below 0.01 % of the thumbnail.
2. **Tiling at 20×**: the slides are scanned at 0.243 µm/px (Radboud) and 0.226 µm/px (Utrecht); 20× = 0.5 µm/px,
   so a 256 px patch covers 256 · 0.5 / mpp = 526.5 or 565.6 level-0 pixels. This reproduces the competition's
   `patch_size_level0` exactly (526.55 for center 0, 565.57 / 564.11 for center 1), which also identifies
   center 0 = Radboud and center 1 = Utrecht. A patch is kept when ≥ 25 % of it is tissue. Patches are read from the
   closest pyramid level and resized to 256 px.
3. **Annotations**: ASAP XML polygons (groups `_0`/`_1` = tumour, `_2` = exclusion) rasterised at 1/16 of level 0;
   every patch gets its tumour fraction.
4. **Encoding**: resize 256 → 224, ImageNet normalisation; ResNet-50 (torchvision ImageNet weights) up to layer 3 +
   global average pooling → 1024-d; UNI ViT-L/16 class token → 1024-d.

| slide | center | µm/px | patches | tumour patches (frac > 0.5) |
|---|---|---|---|---|
| tumor_091 | Utrecht | 0.2263 | 2321 | 154 |
| tumor_084 | Utrecht | 0.2263 | 3416 | 96 |
| tumor_065 | Radboud | 0.2431 | 2485 | 4 (micro-metastasis) |
| normal_108 | Utrecht | 0.2269 | 1086 | 0 |
| normal_042 | Radboud | 0.2431 | 118 | 0 (one small node) |

![overview](results/figures/eda_slides/tumor_091_overview.png)
![zoom](results/figures/eda_slides/tumor_091_zoom.png)

All five: `results/figures/eda_slides/*_overview.png` (thumbnail, tissue mask, patch grid with tumour patches in
red, annotation overlay) and `*_zoom.png` (the largest tumour region at 1.25×, 5× and 20×). The tissue mask misses
pale adipose tissue around the node (low saturation), which carries no diagnostic information here.
Tumour regions are small: 6.6 %, 2.8 % and 0.16 % of the patches of the three tumour slides, so a slide-level label
is driven by a minority of instances, as the standard MIL assumption describes.

**Which encoder separates tumour patches better?** UMAP of all 9 426 patches, coloured by annotation and by center,
and a linear probe trained on two tumour slides and tested on the third (leave-one-slide-out):

| | ResNet-50 | UNI |
|---|---|---|
| linear probe, tumour vs normal patch, leave-one-tumour-slide-out AUC (tumor_091 / 084 / 065) | 0.903 (0.82 / 0.89 / 1.00) | **0.9998** (1.00 / 1.00 / 1.00) |
| UMAP silhouette by tumour annotation | −0.14 | **0.10** |
| UMAP silhouette by center | 0.72 | 0.50 |

![umap](results/figures/eda_slides/umap_encoders.png)

**UNI separates tumour patches far better.** A linear classifier trained on the patches of two slides finds the
tumour patches of the third slide almost perfectly with UNI (AUC 0.9998, also for the 4-patch micro-metastasis of
tumor_065), but only at 0.82–0.89 with ResNet-50 on the two Utrecht slides. In the ResNet-50 UMAP the patches
cluster by center (silhouette 0.72) and tumour patches are scattered; in the UNI UMAP the tumour patches form their
own regions, and the center is less dominant, though still linearly readable (section 2.2). This is the patch-level
explanation of the gap between the encoders in section 5.

### 2.2 Competition data

`scripts/eda_competition.py` → `results/tables/eda_*.csv`, `results/figures/eda/`.

**Labels per center.** Center 0: 171 slides (41.5 % tumour); center 1: 99 slides (40.4 % tumour). Test: 74 / 55.
The folds are stratified on label × center, so this balance holds in every fold.

**Bag sizes.** Median 4.8k (center 0 normal), 7.4k (center 0 tumour), 9.0k / 9.3k (center 1 normal / tumour).
Bag size alone predicts the label with AUC 0.60 overall, 0.67 in center 0 and 0.52 in center 1: tumour slides of
center 0 contain more tissue. Bag sizes differ by two orders of magnitude (118 – 34 960), which is why we train with
one bag per step (no padding, no sampling).

![bag sizes](results/figures/eda/bag_sizes.png)

**Feature shift between centers.** A logistic regression on slide-mean features separates the two centers with
CV AUC 1.00 for both encoders, also among normal slides only and also from single random patches (patch-level
AUC 1.00). The standardised mean difference between centers exceeds 0.5 for 74 % (ResNet-50) and 82 % (UNI) of the
feature dimensions. UNI is *not* stain-invariant: scanner and staining remain linearly readable.

![center shift](results/figures/eda/center_shift_uni.png)

**Hidden stratification: two scanner calibrations in center 1.** The patch side differs inside center 1 (564.11 vs
565.57 level-0 px, i.e. 0.2269 vs 0.2263 µm/px), and the two calibrations have very different label rates:

| split | center | patch side | normal | tumour |
|---|---|---|---|---|
| train | 0 | 526.55 | 100 | 71 |
| train | 1 | 564.11 | 38 | 7 (16 %) |
| train | 1 | 565.57 | 21 | 33 (61 %) |
| test | 0 | 526.55 | 74 slides | |
| test | 1 | 565.57 | 53 slides | |
| test | 1 | 564.11 / 562.60 | 1 + 1 slides | |

The calibration is a near-perfect proxy of the scan session: among center-1 *normal* slides it is predicted from the
slide-mean features with AUC 0.98 (ResNet-50) / 1.00 (UNI). So a model can learn "this scan batch → tumour".

**Train-vs-test shift.** Adversarial validation (train vs test, slide-mean features, 5-fold LR):

| | ResNet-50 | UNI |
|---|---|---|
| center 0, train vs test | 0.50 | 0.53 |
| center 1, train vs test | 0.96 | 0.99 |
| center 1, calibration 565.57 only, train vs test | 0.99 | 1.00 |

Center-0 test slides come from the training distribution; **center-1 test slides (55 of 129, 43 %) are a different
scan batch from every center-1 training slide**, even within the same calibration. No CV on the training slides can
measure performance on them. This is the main risk for the private leaderboard and the motivation of the
`slide_norm` component of our modification (section 8).

**Per-slide feature standardisation removes the center signal.** Subtracting each slide's mean feature and dividing
by its standard deviation (over the slide's patches) drops the patch-level center AUC from 1.00 to 0.50 (both
encoders). On the EDA slides, it lowers the leave-one-slide-out tumour-patch probe of ResNet-50 from 0.90 to 0.87,
so it is not free: it is tested as a hypothesis, not assumed.

## 3. Validation protocol and metrics

* **Folds.** Stratified 5-fold CV on the 270 training slides with strata label × center
  (`results/folds.csv`, created once with seed 0 and reused by every experiment). Each validation fold has
  54 slides (≈ 22 tumour, ≈ 20 from center 1).
* **Seeds.** Every method runs with seeds 0, 1, 2 (initialisation, bag order, dropout, sampling). We report the
  CV AUC as mean ± std over seeds of the mean fold AUC, the fold-to-fold std, and the AUC of the pooled OOF
  predictions averaged over seeds.
* **Fixed budget, no early stopping.** AdamW (lr 1e-4, weight decay 1e-4), 1 warm-up epoch then cosine decay,
  30 epochs, one bag per step, gradient clipping at 5, float16 autocast. The model after the last epoch is
  evaluated, so the val fold is never used for selection and the OOF predictions are unbiased. 30 epochs were fixed
  from one timing fold (UNI fold 0): every method had converged by epoch 10–15.
* **Test predictions** = mean over the 5 fold models × 3 seeds (15 models).
* **Stress test for the scanner shift: leave-one-center-out** (`results/folds_loco.csv`): train on one center,
  validate on the other. It is the closest thing to the center-1 test batch we can build from labelled data.
* **Selection of submissions by CV, not public** (section 7).

**Metrics.** ROC AUC (competition metric) plus:

| metric | why |
|---|---|
| PR AUC | ranking quality focused on the positive class (41 % tumour) |
| balanced accuracy, F1 at p = 0.5 | do the probabilities give usable hard decisions, not only a ranking |
| specificity at 95 % sensitivity | a screening operating point: how many normal slides can be cleared while missing ≤ 1 in 20 metastatic ones |
| Brier score, NLL | calibration; AUC is blind to any monotone rescaling |
| AUC per center | does the ranking hold within each hospital or ride on the center shift |

## 4. Methods

A slide is a bag X = {x_1, …, x_K} of patch features, x_k ∈ R^1024, with label Y ∈ {0, 1} and unknown patch labels
y_k. The standard MIL assumption: Y = max_k y_k (a slide is metastatic iff at least one patch is). All models are in
`src/camil/models.py` and `src/camil/own.py`; all output one logit.

**Baselines** (`scripts/baselines.py`): z = mean_k x_k or z = max_k x_k (element-wise), then standardisation and
logistic regression (C chosen by an inner 5-fold CV on the training folds only) or a one-hidden-layer MLP.

**MaxMIL** (instance-level): s_k = MLP(x_k), Ŷ = max_k s_k. The direct implementation of the standard assumption.

**ABMIL** (Ilse et al., 2018), gated: h_k = ReLU(W x_k),
u_k = w^T (tanh(V h_k) ⊙ σ(U h_k)), a_k = exp(u_k) / Σ_j exp(u_j), z = Σ_k a_k h_k, Ŷ = c^T z.
Permutation invariant because the softmax and the weighted sum are symmetric in k.

**CLAM-SB** (Lu et al., 2021): ABMIL + instance clustering loss. For the true class c, the k = 8 most attended
patches get pseudo-label "c-positive", the 8 least attended "c-negative", and an instance classifier of class c is
trained on them: L = 0.7 · BCE(Ŷ, Y) + 0.3 · CE(instance). The pseudo-labels come from the attention itself.

**DSMIL** (Li et al., 2021): stream 1, instance scores c_k = w^T x_k and max-pooling; stream 2, the critical patch
m = argmax_k c_k, queries q_k = Q(x_k), A_k = softmax_k(⟨q_k, q_m⟩ / √d), b = Σ_k A_k V(x_k), bag score from a
1-D convolution over b. Ŷ = (σ(max_k c_k) + σ(bag score)) / 2, loss = mean of both BCEs.

**TransMIL** (Shao et al., 2021): h = ReLU(W x), tokens laid out on a √K × √K square (padded by repeating the first
tokens), a class token, Nyström self-attention layer (m = 256 landmarks, 6 pseudo-inverse iterations, O(K m)
instead of O(K²)), PPEG (depthwise 7×7 + 5×5 + 3×3 convolutions on the token square as a conditional position
encoding), a second Nyström layer, class token → linear. Its "attention map" is the exact class-token attention of
the last layer.

**ASMIL** (Ye et al., ICLR 2026), re-implemented from the paper and the released code
([github.com/Linfeng-Ye/ASMIL](https://github.com/Linfeng-Ye/ASMIL)): 1024 → 128 reduction, T = 8 learned query
tokens with 8-head cross-attention over the patches, a class token attending over the T token features, linear
head. Two stabilisers of attention: (i) **anchor model**: an EMA copy (decay 0.999 per step) of the attention part
whose attention logits, normalised with the **normalised sigmoid** sigmax(u)_k = σ(u_k / τ) / Σ_j σ(u_j / τ) at
τ = 0.5, are a soft target for the student's softmax attention, L_kd = −mean(A_anchor ⊙ log A_student);
(ii) **token random dropping**: 2 of the 8 token features are dropped before the class-token attention during
training. Softmax vs normalised sigmoid: if one logit u_1 ≫ others, softmax gives a_1 → 1 (all mass on one patch),
the normalised sigmoid gives at most 1 / (1 + Σ_{j>1} σ(u_j)) because σ saturates at 1, so a single patch cannot take
all the attention. *Note on the released code:* its EMA update only runs when the student weights contain NaN, so
in practice the anchor stays at its random initialisation; we follow the paper (proper EMA) and test the frozen
anchor as a variant (`asmil_frozen_anchor`).

**Ours** — section 8.

## 5. Task 2 results: baselines and MIL methods

CV AUC = mean over 3 seeds of the mean AUC of the 5 val folds (± std over seeds); fold std = std over the
15 (seed, fold) AUCs; the other metrics are computed on the pooled OOF predictions of each seed and averaged.
Time and peak GPU memory per fold on a Tesla T4 (memory excludes the feature bank held on the GPU).
Full table with every metric: `results/tables/summary.md`.

| method | encoder | CV AUC | fold std | PR AUC | bal. acc | spec @ sens 95 | Brier | AUC c0 / c1 | s / fold | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|
| mean-pool + LR | ResNet-50 | 0.770 ± 0.000 | 0.047 | 0.724 | 0.727 | 0.107 | 0.199 | 0.776 / 0.746 | <1 | – |
| max-pool + LR | ResNet-50 | 0.791 ± 0.000 | 0.029 | 0.725 | 0.691 | 0.258 | 0.186 | 0.803 / 0.741 | <1 | – |
| mean-pool + MLP | ResNet-50 | 0.737 ± 0.002 | 0.044 | 0.689 | 0.663 | 0.193 | 0.282 | 0.724 / 0.751 | 1 | – |
| max-pool + MLP | ResNet-50 | 0.772 ± 0.003 | 0.050 | 0.701 | 0.686 | 0.377 | 0.241 | 0.806 / 0.715 | 1 | – |
| MaxMIL | ResNet-50 | 0.657 ± 0.002 | 0.056 | 0.571 | 0.623 | 0.134 | 0.223 | 0.651 / 0.684 | 22 | 251 |
| ABMIL | ResNet-50 | 0.884 ± 0.005 | 0.052 | 0.876 | 0.824 | 0.138 | **0.124** | 0.838 / 0.874 | 34 | 339 |
| CLAM-SB | ResNet-50 | 0.871 ± 0.005 | 0.048 | 0.857 | 0.787 | 0.147 | 0.139 | 0.840 / 0.853 | 44 | 339 |
| DSMIL | ResNet-50 | 0.846 ± 0.001 | 0.055 | 0.840 | 0.752 | 0.287 | 0.169 | 0.831 / 0.864 | 39 | 401 |
| TransMIL | ResNet-50 | **0.894 ± 0.005** | 0.051 | 0.867 | 0.836 | 0.375 | 0.147 | 0.875 / 0.932 | 720 | 2784 |
| ASMIL | ResNet-50 | 0.611 ± 0.008 | 0.074 | 0.476 | 0.500 | 0.021 | 0.266 | 0.587 / 0.514 | 215 | 408 |
| mean-pool + LR | UNI | 0.801 ± 0.000 | 0.073 | 0.770 | 0.696 | 0.396 | 0.201 | 0.782 / 0.811 | <1 | – |
| max-pool + LR | UNI | 0.869 ± 0.000 | 0.059 | 0.846 | 0.751 | 0.509 | 0.144 | 0.873 / 0.858 | <1 | – |
| mean-pool + MLP | UNI | 0.812 ± 0.002 | 0.044 | 0.766 | 0.720 | 0.390 | 0.226 | 0.803 / 0.822 | 1 | – |
| max-pool + MLP | UNI | 0.870 ± 0.002 | 0.058 | 0.826 | 0.745 | 0.530 | 0.183 | 0.863 / 0.857 | 1 | – |
| MaxMIL | UNI | **0.996 ± 0.002** | 0.009 | **0.995** | 0.980 | 0.994 | 0.016 | 0.992 / 1.000 | 22 | 251 |
| ABMIL | UNI | 0.991 ± 0.002 | 0.013 | 0.985 | 0.983 | 0.996 | **0.015** | 0.978 / 1.000 | 33 | 339 |
| CLAM-SB | UNI | 0.991 ± 0.002 | 0.017 | 0.991 | 0.983 | 0.996 | 0.015 | 0.980 / 1.000 | 43 | 339 |
| DSMIL | UNI | 0.983 ± 0.013 | 0.040 | 0.988 | 0.957 | 0.945 | 0.033 | 0.990 / 0.990 | 39 | 401 |
| TransMIL | UNI | 0.994 ± 0.001 | 0.008 | 0.986 | 0.974 | 0.994 | 0.020 | 0.988 / 1.000 | 700 | 2783 |
| ASMIL | UNI | 0.993 ± 0.002 | 0.007 | 0.984 | 0.970 | 0.981 | 0.027 | 0.980 / 1.000 | 213 | 408 |

**Choice of methods.** MaxMIL is the direct implementation of the standard MIL assumption and the
instance-level reference; ABMIL is the embedding-level reference (and the base of CLAM, ACMIL, ASMIL and ours);
CLAM-SB adds instance supervision from attention pseudo-labels; DSMIL combines instance max-pooling with
critical-instance attention; TransMIL models interactions between instances. Together they cover instance vs
embedding level, with and without instance supervision, and with and without patch-patch interactions.

**Encoder vs aggregator.** The encoder dominates. UNI lifts every method by 0.10 (TransMIL) to 0.38 (ASMIL)
AUC, and the six UNI MIL methods are within 0.013 of each other, while on ResNet-50 they span 0.28. Even the
weakest UNI MIL method (DSMIL, 0.983) beats the best ResNet-50 method (TransMIL, 0.894) by 0.09.

**The encoder changes the ranking of methods.** MaxMIL is first on UNI and last but one on ResNet-50; TransMIL is
first on ResNet-50 and second on UNI; ASMIL is third on UNI and collapses on ResNet-50. With UNI a linear patch
classifier separates tumour from normal patches almost perfectly, so the max over patch scores is all one needs;
with ResNet-50 the patch scores are noisy, one false-positive patch flips a normal slide (MaxMIL specificity at
95 % sensitivity 0.13) and pooling over many patches (attention, self-attention) is needed to average the noise.
On UNI, the methods differ more in calibration (Brier 0.015–0.033) and stability than in AUC.

**Fixed pooling is far behind learned pooling.** A metastasis covering 0.2–7 % of the patches barely moves the mean
feature (mean-pool + LR 0.77 / 0.80); the element-wise max keeps more (0.79 / 0.87) but mixes dimensions from
different patches. Learned attention or instance scoring gains 0.10–0.20 AUC.

**Cost.** MaxMIL and ABMIL train a fold in 22–34 s; TransMIL is 20× slower (≈ 12 min per fold, 2.8 GB) because of
the two 512-d Nyström layers on bags of up to 35k tokens; ASMIL's 8 token attentions plus the anchor forward cost
6×. UNI and ResNet-50 bags have the same size and dimension, so cost does not depend on the encoder.

**Optimisation curves** (train/val loss and AUC per epoch for each fold): `results/figures/curves/<encoder>_<run>.png`.
With UNI, ABMIL/CLAM/MaxMIL reach val AUC ≈ 0.99 after 2 epochs and train loss → 0 by epoch 10, after which the val
loss creeps up slightly (overconfidence) while the AUC stays flat; with ResNet-50, attention methods stay at AUC
≈ 0.5–0.6 for 5 epochs, then "find" the tumour patches around epoch 8–10 and settle at a val loss ≈ 0.4.

![curves](results/figures/curves/resnet50_abmil.png)

**ASMIL on ResNet-50 does not train** (train AUC ≈ 0.5 for all 30 epochs, figure `curves/resnet50_asmil.png`),
while on UNI it trains, only later than ABMIL (val AUC 0.80 at epoch 5, 0.995 at epoch 10). The query tokens are
initialised at ~1e-6, so the attention starts uniform, and the distillation target of the anchor is also near
uniform; with weak features the gradient that would break the symmetry is too small within our budget. Checked in
section 8 with `asmil_no_kd` (no distillation) and `asmil_frozen_anchor`.

## 6. Deeper analysis

### 6.1 Attention heat-maps

Grid = `coords / patch_size_level0`; colour = log10(a_k / max a) from −3 to 0; cyan circles = 10 most attended
patches; for TP, the least confident TP, TN, the worst FN and FP of the seed-ensembled OOF predictions
(cases picked from the MaxMIL OOF predictions); attention of seed 0.

![heatmaps uni](results/figures/attention/uni/heatmaps.png)

* **TP**: ABMIL, CLAM and DSMIL concentrate on a few compact regions, MaxMIL lights up whole regions (its "attention"
  is the normalised patch probability, so every tumour patch gets similar mass); ASMIL is smoother (by design).
* **FP (slide_1687, normal, center 0)**: every attention method puts almost all mass on a handful of *isolated*
  patches scattered over the tissue (normalised entropy 0.03–0.07): typical of artefacts or single atypical cells,
  not of a metastasis, which would be a contiguous region. This motivates the spatial component in section 8.
* **FN (slide_6278, slide_6435, tumour, center 0)**: attention is spread over the slide with no hot region; all six
  methods miss these slides (see 6.3).
* **TransMIL**: the class-token attention of the last layer is nearly uniform (entropy 1.00) and changes completely
  between seeds (6.4): after one self-attention layer and PPEG every token already mixes information of the whole
  bag, so the class token's attention over tokens is not a localisation of tumour patches. This is a concrete case of
  "attention weights are not a faithful explanation".

ResNet-50: `results/figures/attention/resnet50/heatmaps.png`.

### 6.2 Attention as weak segmentation on the EDA slides

`scripts/eda_attention.py`: the five fold models (seed 0) of each run applied to the features we extracted from the
EDA slides, attention and slide probability averaged over folds, compared with the rasterised annotation
(tumour patch = tumour fraction > 0.5). These training slides are part of the competition training data, so this is
a qualitative check, not a test score. Full table: `results/tables/eda_attention_vs_annotation.csv`.

| encoder / run | attention AUC (091 / 084 / 065) | attention mass on tumour (091 / 084 / 065) | P@10 (091 / 084 / 065) |
|---|---|---|---|
| tumour share of the patches | | 0.066 / 0.028 / 0.002 | max 1 / 1 / 0.4 |
| UNI MaxMIL | 0.998 / 0.998 / 1.000 | 0.91 / 0.88 / 0.36 | 1.0 / 1.0 / 0.4 |
| UNI ABMIL | 0.998 / 0.995 / 0.999 | **0.96 / 0.93 / 0.56** | 1.0 / 0.9 / 0.4 |
| UNI CLAM-SB | 0.997 / 0.996 / 0.999 | 0.95 / 0.91 / 0.55 | 1.0 / 0.9 / 0.4 |
| UNI DSMIL | 0.997 / 0.994 / 0.999 | 0.88 / 0.67 / 0.32 | 1.0 / 0.6 / 0.4 |
| UNI TransMIL | 0.85 / 0.83 / 0.91 | 0.08 / 0.03 / 0.00 | 0.6 / 0.0 / 0.0 |
| UNI ASMIL | 0.997 / 0.993 / 0.999 | 0.55 / 0.18 / 0.05 | 1.0 / 0.7 / 0.4 |
| ResNet-50 ABMIL | 0.96 / 0.88 / 0.99 | 1.00 / 0.68 / 0.41 | 1.0 / 1.0 / 0.2 |
| ResNet-50 TransMIL | 0.42 / 0.53 / 0.33 | 0.06 / 0.03 / 0.00 | 0.0 / 0.0 / 0.0 |

![attention vs annotation](results/figures/eda_slides/attention_vs_annotation_uni.png)

* **With UNI, attention is a good weak segmentation.** ABMIL, CLAM and MaxMIL rank tumour patches above normal ones
  with AUC ≥ 0.995 and put 88–96 % of their attention on tumour that covers 3–7 % of the tissue. On tumor_065,
  a micro-metastasis of 4 patches among 2485, ABMIL puts 56 % of the attention on those 4 patches and all of them
  are in its top-10 (P@10 = 0.4 is the maximum possible).
* **ASMIL ranks patches as well (AUC ≥ 0.993) but spreads the mass** (18–55 % on tumour): the normalised-sigmoid
  anchor deliberately prevents concentration. Good for stability (section 6.4), worse as a segmentation.
* **TransMIL's class-token attention is not a segmentation** (AUC 0.83–0.91 with UNI, below 0.5 with ResNet-50,
  attention mass equal to the area share), even though its slide predictions are correct.
* **ResNet-50 ABMIL finds the large metastases** (tumor_091 mass 1.00) but its slide probabilities are moderate
  (0.67–0.95), and the micro-metastasis gets 0.67.
* Normal slides: every UNI model gives p ≤ 0.006; ResNet-50 models give 0.15–0.56.

**Limitations of attention-as-segmentation.** The resolution is one patch (128 µm); attention is relative within a
slide (it sums to 1, so a normal slide also has "hot" patches, see the FP in 6.1); it is trained only to serve the
slide label, so it may highlight the most discriminative part of a tumour rather than all of it; and it varies
between seeds (6.4).

### 6.3 Error analysis

`scripts/attention.py errors` → `results/tables/errors_<encoder>.csv`, `hard_slides_<encoder>.csv`,
`results/figures/attention/<encoder>/errors_<run>.png`. Threshold 0.5 on the seed-mean OOF probability.

| | UNI ABMIL | UNI MaxMIL | ResNet-50 ABMIL | ResNet-50 TransMIL |
|---|---|---|---|---|
| FN / FP (of 111 / 159) | 3 / 1 | 4 / 1 | 35 / 6 | 24 / 11 |
| FN rate center 0 / 1 | 4.2 % / 0 % | 5.6 % / 0 % | 35 % / 25 % | 23 % / 20 % |
| FP rate center 0 / 1 | 1 % / 0 % | 1 % / 0 % | 5 % / 1.7 % | 7 % / 6.8 % |
| median bag size FN vs TP | 4.9k vs 8.2k | 6.3k vs 8.2k | 5.7k vs 9.1k (p = 0.003) | 6.4k vs 8.5k |
| attention entropy TP / FN | 0.42 / 0.61 | 0.50 / 0.31 | 0.28 / 0.62 | – |
| attention entropy TN / FP | 0.73 / 0.17 | 0.67 / 0.06 | 0.66 / 0.31 | – |

* **All UNI errors are in center 0**; in center 1 every UNI MIL method has AUC 1.000 on the OOF predictions.
  Four slides (3 tumour, 1 normal, all center 0) are misclassified by at least five of the six UNI methods; they are
  candidates for very small metastases (isolated tumour cells) or label noise.
* **False negatives are *small* bags, not large ones.** The attention-dilution argument (Exercise 1: a fixed tumour
  region gets less softmax mass as normal patches are added) predicts FN in *large* bags; we see the opposite.
  Missed metastases are in slides with less tissue, where the tumour is presumably also small in absolute size, and
  attention on them is diffuse (ResNet-50 FN entropy 0.62 vs 0.28 for TP): the model did not find the tumour, rather
  than finding it and diluting it.
* **False positives have very concentrated attention** (entropy 0.17 vs 0.73 for true negatives on UNI ABMIL): a few
  isolated patches drive the decision.
* With ResNet-50, the probability of tumour slides grows with bag size (Spearman 0.17–0.26), and errors are spread
  over both centers (28 slides are missed by at least five of six methods, 21 of them in center 0).

![errors](results/figures/attention/resnet50/errors_abmil.png)

### 6.4 Stability of attention across epochs and seeds

Across epochs (seed 0, val slides, Spearman correlation and top-10 overlap with the final attention,
`stability_epochs.png`): attention rankings converge by epoch 10 (Spearman > 0.95 for every method on UNI); the set
of the 10 most attended patches keeps changing until epoch 15–20. ASMIL and DSMIL settle last.

![stability](results/figures/attention/uni/stability_epochs.png)

Across seeds (final attention, mean over slides of the pairwise Spearman / top-10 overlap between seeds 0, 1, 2,
`results/tables/stability_seeds_<encoder>.csv`):

| | UNI Spearman (normal / tumour) | UNI top-10 overlap (normal / tumour) | ResNet-50 Spearman | ResNet-50 top-10 |
|---|---|---|---|---|
| MaxMIL | 0.91 / 0.89 | 0.65 / 0.62 | 0.94 / 0.95 | 0.87 / 0.88 |
| ABMIL | 0.85 / 0.86 | 0.44 / 0.70 | 0.94 / 0.91 | 0.68 / 0.83 |
| CLAM-SB | 0.86 / 0.85 | 0.43 / 0.69 | 0.31 / 0.49 | 0.46 / 0.73 |
| DSMIL | 0.51 / 0.66 | 0.11 / 0.53 | 0.82 / 0.88 | 0.52 / 0.65 |
| TransMIL | 0.03 / 0.18 | 0.04 / 0.02 | 0.07 / 0.06 | 0.02 / 0.01 |
| ASMIL | 0.86 / 0.89 | 0.62 / 0.78 | 0.91 / 0.93 | 0.49 / 0.47 |

On tumour slides the top-10 patches agree between seeds much more than on normal slides (there is a real target to
find); ASMIL has the most seed-stable top-10 set on UNI, which is what its anchor is designed for; TransMIL's
class-token attention is not reproducible between seeds at all; DSMIL's critical-instance attention depends on which
patch happens to win the argmax.

## 7. Validation vs leaderboard

Every submission is logged with its CV score in `results/submissions/log.csv` (`scripts/submit.py`); the CV of a
submission is the AUC of its OOF predictions averaged in the same way as its test predictions.

<!-- LB_ROWS -->

**The public part cannot rank models.** All UNI submissions score exactly 1.000 on the 38 public slides
(≈ 15 tumour): with near-perfect features a perfect ranking of 38 slides is easy, and the course baseline is also at
1.000. A single swapped (tumour, normal) pair among ≈ 15 × 23 pairs changes the public AUC by 0.003, so even
non-saturated public scores would be noisy at the precision that separates our UNI models (≤ 0.013 CV AUC).
The private part has 91 slides; given the train/test shift of center 1 (section 2.2) we expect the private AUC to be
below the CV AUC, and we select the final submissions by CV (and by leave-one-center-out robustness), never by
public score.

## 8. Task 3: our modification

### 8.1 Motivation: failure modes found in Tasks 1–2

| failure mode | evidence | component |
|---|---|---|
| scanner / stain / batch shift | centers and center-1 scan batches separable with AUC 1.00; center-1 test slides are a new batch (2.2) | **slide_norm** |
| tumour not found (ResNet-50 FN) | FN have diffuse attention (entropy 0.62 vs 0.28) and smaller bags (6.3) | **topk** |
| attention concentrated on isolated patches (FP) | FP entropy 0.03–0.17; hot patches scattered, not a region (6.1, 6.3) | **spatial**, **patch_drop** |

The hypotheses (H10–H14 in [HYPOTHESES.md](HYPOTHESES.md)) were committed before any Task 3 run.

### 8.2 Method (`src/camil/own.py`)

Gated ABMIL (section 4) with four switchable components:

1. **slide_norm** — per-slide feature standardisation before the network:
   x̃_k = (x_k − μ_X) / (σ_X + ε), with μ_X, σ_X the mean and std of each feature dimension over the patches of the
   slide. A scanner or stain change that shifts or scales the features of a whole slide is removed; what remains is
   how a patch differs from the rest of its own slide, which is what a metastasis is. On the competition features it
   drops the patch-level center AUC from 1.00 to 0.50. It needs no statistics of the test set and works per slide,
   so it also applies to a new scan batch.
2. **spatial** — context from tissue neighbours on the real grid g_k = coords_k / patch_size_level0:
   the embeddings h_k are scattered to a dense H × W map, a depthwise 3 × 3 convolution (initialised to the mean)
   averages each patch with its neighbours, normalised by the number of tissue neighbours, and the result is added
   back through a linear layer initialised to zero: h'_k = h_k + P · ReLU(mean_{j ∈ N(k)} D_j h_j). At initialisation
   the model is exactly ABMIL. Unlike TransMIL's PPEG, the neighbourhood is the true spatial one.
3. **topk** — a bag-size-invariant instance branch: s_k = wᵀ h'_k, Ŷ_inst = mean of the 8 largest s_k, trained with
   its own BCE; the slide logit is (Ŷ_att + Ŷ_inst) / 2 and L = BCE(Ŷ_att, Y) + BCE(Ŷ_inst, Y). It adds the
   max-like sensitivity of MaxMIL (best on UNI) to attention pooling (best on ResNet-50), with k = 8 instead of 1 to
   be less sensitive to a single noisy patch.
4. **patch_drop** — during training a random fraction r ~ U[0, 0.5] of the patches of every bag is removed, so the
   model cannot rely on a few memorised patches (against over-concentrated attention, cf. ACMIL's masking).

**Ablations.** Each component alone on top of ABMIL (`abmil_norm`, `abmil_spatial`, `abmil_topk`, `abmil_drop`)
and each component removed from the full model (`ours_no_norm`, `ours_no_spatial`, `ours_no_topk`,
`ours_no_drop`); same folds, seeds and budget as Task 2. ASMIL diagnostics: `asmil_no_kd` (no anchor distillation)
and `asmil_frozen_anchor` (anchor never updated, as in the released code). Robustness to the scanner shift:
leave-one-center-out (train on one center, test on the other) for the main methods.

<!-- TASK3_RESULTS -->

<!-- CONCLUSIONS -->

## 10. Failed ideas and surprises

* **ASMIL does not train on ResNet-50 features** within the shared budget (CV AUC 0.61, train AUC ≈ 0.5 for 30
  epochs), while it is among the best on UNI. Diagnosed in section 8.
* **MaxMIL on ResNet-50** (0.66): the standard MIL assumption implemented literally is the worst MIL method when patch
  features are not discriminative; one false-positive patch decides a normal slide.
* **Fixed pooling + MLP is worse than + LR** on ResNet-50 (mean 0.74 vs 0.77): with 216 training slides per fold a
  1024 → 256 MLP overfits the pooled vector.
* **H3 rejected:** we expected UNI to be more stain-invariant than ResNet-50; both separate the centers perfectly and
  UNI even more strongly (standardised mean difference 1.64 vs 1.18).
* **H8 (dilution) rejected:** false negatives are small bags with diffuse attention, not large bags.
* **TransMIL attention is not interpretable** although TransMIL is the best ResNet-50 model and second on UNI.
* **The public leaderboard is saturated** (every UNI submission scores 1.000 on 38 slides), so it cannot be used
  for model selection at all (section 7).
* **ASMIL's released code** never updates its EMA anchor (it only does so when the weights contain NaN).
* **Engineering:** TransMIL took 25 min per fold in float32 (12 min with float16 autocast, Nyström pseudo-inverse
  kept in float32); the full grid would not fit a 12-hour Kaggle session without autocast and the 50 → 30 epoch
  budget (justified by the curves: every method had converged by epoch 10–15).

## 11. Reproduction

```bash
uv sync --group dev                     # CPU environment for analysis, tests, baselines
uv run pytest -q                        # model / pipeline tests (17)
```

Training runs on Kaggle GPUs (2× T4) where the competition files are mounted; `remote/kaggle.py` zips `src/`,
`scripts/`, `config.yaml` and the fold file into a notebook, runs one command list per GPU and pulls `results/`
back:

```bash
python remote/kaggle.py push grid1 --gpu0 "python scripts/run_cv.py --encoder resnet50 --runs abmil" \
                                   --gpu1 "python scripts/run_cv.py --encoder uni --runs abmil"
python remote/kaggle.py wait grid1 && python remote/kaggle.py pull grid1
```

Any (encoder, method) run is reproduced from `config.yaml` with
`python scripts/run_cv.py --encoder <resnet50|uni> --runs <run>`; it writes `results/runs/<encoder>/<run>/`:
`fold_metrics.csv` (per fold and seed), `oof.csv` (out-of-fold predictions), `test_pred.csv`, `history.csv`
(train/val loss and AUC per epoch), `summary.json`, attention `.npz` files and fold models.
Leave-one-center-out: add `--folds-file results/folds_loco.csv --out results/runs_loco`.

| step | command |
|---|---|
| per-slide feature summaries (Kaggle) | `python scripts/prep_features.py`, `python scripts/export_coords.py` |
| EDA of the competition data | `python scripts/eda_competition.py` |
| baselines | `python scripts/baselines.py` |
| original slides | `python scripts/eda_slides.py extract --encoders resnet50 uni`, `... figures`, `... umap --encoders resnet50 uni` |
| attention on the EDA slides | `python scripts/eda_attention.py` |
| heat-maps, errors, stability | `python scripts/attention.py heatmaps|errors|stability --encoder uni --runs ...` |
| tables and curves | `python scripts/report.py summary|curves|lb` |
| submissions | `python scripts/submit.py both uni/maxmil --name uni_maxmil`, `python scripts/submit.py scores` |
