# AI401 Assignment 4: multiple instance learning for CAMELYON-16 whole-slide images

Slide-level metastasis detection in sentinel lymph nodes from frozen patch features (256 px at 20×) of two
encoders, an ImageNet ResNet-50 truncated after layer 3 and the pathology foundation model UNI. Pooling baselines,
five MIL aggregators and ASMIL are compared under one validation protocol; attention is checked against the
pathologists' tumour annotations on a few original slides; a MIL modification is proposed, motivated by the failure
modes we found, and ablated component by component.

**Summary.**
* *Task 2: the encoder decides.* UNI features give CV AUC 0.983–0.996 for every MIL method (best: MaxMIL 0.996,
  public 1.000). ResNet-50 features give 0.61–0.89 (best Task 2 method: TransMIL 0.894, public 0.863). Most of that
  ResNet-50 spread is the feature scale: with standardised input four of the five aggregators gain 0.04–0.28
  (section 8.8).
* *Task 3: our modification.* ABMIL plus four components motivated by the failure modes we found. The full model
  only matches TransMIL. Only input standardisation helps: ResNet-50 0.884 → 0.924, public 0.836 → 0.898, robust
  under leave-one-center-out. The pre-registered controls show that the gain comes from the feature scale, not from
  removing center differences (H16 rejected).
* *ASMIL.* Its collapse on ResNet-50 (0.61) has the same cause (H15: 0.865 with standardised input), not its
  distillation loss (H14 rejected).
* *Follow-up (section 8.8).* Standardised input for every aggregator (H17): MaxMIL 0.657 → 0.935, CLAM-SB and
  DSMIL +0.04–0.05, TransMIL no gain. The best ResNet-50 submission is an ensemble of the two standardised ABMILs
  (public 0.952). Standardised MaxMIL is best by CV and leave-one-center-out but fails on the new scan batch of the
  test set (public 0.818). A label-free threshold for a new center helps on average, not for every model (H18).
* *Evaluation.* Differences are judged by paired comparisons over 15 (seed, fold) pairs and by a
  leave-one-center-out stress test. The stress test exposes failures the standard CV hides (TransMIL, DSMIL and
  ASMIL on UNI; CLAM-SB and DSMIL on ResNet-50) and decided the final submissions: `uni_maxmil` and `uni_abmil`.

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
weakest UNI MIL method (DSMIL, 0.983) beats the best ResNet-50 method (TransMIL, 0.894) by 0.09. Part of the
ResNet-50 deficit is not the features' content but their scale. The raw ResNet-50 features have per-dimension std
0.06. Standardising them lifts ABMIL from 0.884 to 0.925, ASMIL from 0.611 to 0.865, CLAM-SB from 0.871 to
0.919, DSMIL from 0.846 to 0.884 and MaxMIL from 0.657 to 0.935. Only TransMIL does not gain (0.894 → 0.883;
sections 8.6–8.8).

**The encoder changes the ranking of methods.** MaxMIL is first on UNI and last but one on ResNet-50; TransMIL is
first on ResNet-50 and second on UNI; ASMIL is third on UNI and collapses on ResNet-50. With UNI a linear patch
classifier separates tumour from normal patches almost perfectly, so the max over patch scores is all one needs;
with ResNet-50 we first explained MaxMIL's failure by noisy patch scores: one false-positive patch flips a normal
slide (specificity at 95 % sensitivity 0.13), and pooling over many patches is needed to average the noise.
Section 8.8 shows that this explanation is wrong. Raw-feature MaxMIL underfits (train AUC 0.73 after 30 epochs),
and with standardised input it is the best ResNet-50 method by CV (0.935). The ResNet-50 ranking in this table
mostly ranks how each aggregator copes with unscaled input.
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
while on UNI it trains, only later than ABMIL (val AUC 0.80 at epoch 5, 0.995 at epoch 10). Our first guess, the
near-uniform distillation target of the anchor, was wrong: ASMIL without distillation fails in exactly the same way.
The cause is the scale of the ResNet-50 features (section 8.6).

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

| submission | runs | CV AUC (OOF, as submitted) | CV AUC (fold mean) | public AUC |
|---|---|---|---|---|
| uni_maxmil | `uni/maxmil` | 0.994 | 0.996 | 1.000 |
| uni_ens4 | `uni/maxmil` + `uni/transmil` + `uni/asmil` + `uni/abmil` | 0.993 | 0.994 | 1.000 |
| uni_transmil | `uni/transmil` | 0.993 | 0.994 | 1.000 |
| uni_abmil | `uni/abmil` | 0.990 | 0.991 | 1.000 |
| r50_ens_maxmil_norm | `resnet50/maxmil_gstd` + `resnet50/abmil_norm` | 0.951 | 0.929 | 0.889 |
| r50_maxmil_gstd | `resnet50/maxmil_gstd` | 0.948 | 0.935 | 0.818 |
| r50_ens_norm_gstd | `resnet50/abmil_norm` + `resnet50/abmil_gstd` | 0.936 | 0.924 | **0.952** |
| r50_abmil_norm | `resnet50/abmil_norm` | 0.928 | 0.924 | 0.898 |
| r50_transmil | `resnet50/transmil` | 0.922 | 0.894 | 0.863 |
| r50_abmil_gstd | `resnet50/abmil_gstd` | 0.922 | 0.925 | 0.925 |
| r50_abmil | `resnet50/abmil` | 0.857 | 0.884 | 0.836 |
| r50_clam_sb | `resnet50/clam_sb` | 0.852 | 0.871 | 0.797 |
| uni_meanpool_lr | `uni/meanpool_lr` | 0.797 | 0.801 | 0.800 |
| r50_maxmil | `resnet50/maxmil` | 0.653 | 0.657 | 0.702 |

CV vs public over 14 submissions: Pearson 0.88, Spearman 0.86. Over the 10 submissions below 1.000: Spearman 0.65,
mean public − CV −0.029. Before the standardised MaxMIL submissions these were 0.96 and 0.94. Most of the drop
comes from standardised MaxMIL: its public AUC is 0.130 below its CV, and no other submission differs by more than
0.07. Section 8.8 traces this to the new scan batch of center 1 in the test set.

**The public part cannot rank models.** All UNI submissions score exactly 1.000 on the 38 public slides
(≈ 15 tumour): with near-perfect features a perfect ranking of 38 slides is easy, and the course baseline is also at
1.000. A single swapped (tumour, normal) pair among ≈ 15 × 23 pairs changes the public AUC by 0.003, so even
non-saturated public scores would be noisy at the precision that separates our UNI models (≤ 0.013 CV AUC).
The private part has 91 slides; given the train/test shift of center 1 (section 2.2) we expect the private AUC to be
below the CV AUC, and we select the final submissions by CV (and by leave-one-center-out robustness), never by
public score. By both criteria the final pair is `uni_maxmil` and `uni_abmil` (section 8.5).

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
   so it also applies to a new scan batch. (This was the motivation. Section 8.7 shows that its gain on ResNet-50
   comes from the feature scale, not from removing the offsets.)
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

### 8.3 Ablation

Same folds, seeds and budget as Task 2. Δ = mean over the 15 (seed, fold) pairs of the variant's fold AUC minus
ABMIL's fold AUC on the same seed and fold; w/t/l = pairs where the variant wins / ties / loses. Time per fold on a
Tesla T4 (ResNet-50; UNI is the same). Full table: `results/tables/task3.md` (`scripts/report.py task3`).

| variant | ResNet-50 CV AUC | Δ vs ABMIL (w/t/l) | PR AUC | spec @ sens 95 | Brier | UNI CV AUC | Δ vs ABMIL (w/t/l) | UNI Brier | s / fold |
|---|---|---|---|---|---|---|---|---|---|
| ABMIL (base) | 0.884 ± 0.005 | | 0.876 | 0.138 | 0.124 | 0.991 ± 0.002 | | 0.015 | 34 |
| + slide_norm | **0.924 ± 0.012** | **+0.039 (12/0/3)** | 0.904 | **0.526** | 0.115 | 0.990 ± 0.005 | −0.001 (3/9/3) | **0.011** | 36 |
| + spatial | 0.868 ± 0.013 | −0.016 (5/0/10) | 0.872 | 0.212 | 0.140 | 0.989 ± 0.003 | −0.003 (2/10/3) | 0.021 | 109 |
| + top-k branch | 0.873 ± 0.026 | −0.011 (10/0/5) | 0.847 | 0.270 | 0.148 | 0.996 ± 0.000 | +0.005 (5/10/0) | 0.016 | 35 |
| + patch_drop | 0.885 ± 0.006 | +0.001 (7/2/6) | 0.878 | 0.157 | 0.122 | 0.995 ± 0.000 | +0.004 (5/8/2) | 0.014 | 34 |
| full model (all four) | 0.892 ± 0.004 | +0.007 (7/0/8) | 0.894 | 0.218 | 0.118 | 0.991 ± 0.006 | −0.001 (4/7/4) | 0.018 | 119 |
| full − slide_norm | 0.822 ± 0.032 | −0.062 (6/0/9) | 0.818 | 0.214 | 0.160 | **0.997 ± 0.001** | +0.005 (5/7/3) | 0.017 | 100 |
| full − spatial | 0.920 ± 0.005 | +0.036 (13/0/2) | **0.915** | 0.296 | **0.108** | **0.997 ± 0.001** | +0.005 (5/8/2) | 0.017 | 42 |
| full − top-k | 0.890 ± 0.016 | +0.006 (6/0/9) | 0.883 | 0.258 | 0.131 | 0.994 ± 0.004 | +0.003 (4/10/1) | 0.011 | 102 |
| full − patch_drop | 0.884 ± 0.005 | +0.000 (6/0/9) | 0.888 | 0.247 | 0.134 | 0.994 ± 0.005 | +0.003 (4/8/3) | 0.021 | 119 |

![paired ablation](results/figures/task3/ablation_paired.png)

**ResNet-50: one component carries everything.**

* **slide_norm** is the only component that helps, and it helps on every metric: +0.039 AUC over ABMIL (better
  in 12 of 15 paired folds), PR AUC 0.876 → 0.904, specificity at 95 % sensitivity 0.14 → 0.53 (at the screening
  operating point it clears half of the normal slides instead of one in seven), better calibration, both centers
  (per-center AUC 0.838 → 0.908 and 0.874 → 0.943). False negatives drop from 35 to 21 of 111
  (`results/tables/errors_resnet50_task3.csv`). **ABMIL + slide_norm is the best ResNet-50 model of the study**,
  above TransMIL (0.894) at 1/20 of its training time. Removing slide_norm from the full model costs 0.069, the
  largest effect in the table.
* **spatial hurts**: −0.016 on its own, and removing it from the full model gives +0.028 (14 of 15 pairs), at 3× the
  training time. It does what it was built for, attention entropy of normal slides goes up (0.66 → 0.88), but this
  does not reduce false positives (9 vs 6) and the smoothing blurs small tumours (FN 36 vs 35).
* **top-k branch**: −0.011 on its own with 5× the seed std (one fold of seed 0 collapses to 0.62); neutral inside the full
  model. It does not reduce false negatives (40 vs 35).
* **patch_drop**: neutral (+0.001; +0.007 inside the full model).
* **Interactions.** Without slide_norm, spatial + top-k + patch_drop together are worse than ABMIL (0.822); with
  slide_norm they are harmless. The full model as pre-registered (0.892) only matches TransMIL, because the two
  components that hurt eat most of slide_norm's gain.

**UNI: everything within the noise.** All variants are within ±0.006 of ABMIL, below the fold std (0.013). The
max-like components help a little (top-k +0.005 with no losing fold, patch_drop +0.004): ABMIL + top-k reaches
MaxMIL's 0.996, consistent with MaxMIL being the best UNI method. slide_norm does not change the ranking but gives,
together with `ours_no_topk` (which also contains it), the best calibration of all UNI models (Brier 0.011).

**Attention.** On the annotated EDA slides (section 6.2), slide_norm turns ResNet-50 attention into a sharp weak
segmentation: ABMIL + slide_norm puts 99.9 / 99.4 / 99.7 % of its attention on tumour (tumor_091 / 084 / 065) vs
100 / 68 / 41 % for ABMIL, and gives p = 1.00 to the micro-metastasis tumor_065 (ABMIL 0.67). The price is
reproducibility: attention rankings agree less between seeds (Spearman 0.94 → 0.59 on ResNet-50 normal slides,
0.85 → 0.06 on UNI normal slides; `stability_seeds_<encoder>_task3.csv`). On a normal slide there is no target, and
after standardisation every patch is "average", so which patches get the attention is arbitrary; on tumour slides
the top-10 overlap stays at 0.64–0.68.

### 8.4 Comparison with ASMIL and the best Task 2 method

Paired over the same 15 (seed, fold) pairs: Δ ± standard error, w/t/l, Wilcoxon signed-rank p (the 15 pairs are
not independent, the 3 seeds share folds, so p is optimistic), the fold-to-fold std of the first model, and the
difference of the pooled OOF AUC (seed ensemble) with a 95 % bootstrap CI over slides.

| encoder | comparison | Δ AUC ± SE | w/t/l | Wilcoxon p | fold std | OOF Δ [95 % CI] |
|---|---|---|---|---|---|---|
| ResNet-50 | ours (full) − ASMIL | +0.281 ± 0.029 | 15/0/0 | <0.001 | 0.077 | +0.314 [+0.236, +0.397] |
| ResNet-50 | ours (full) − TransMIL | −0.002 ± 0.012 | 9/1/5 | 0.73 | 0.077 | −0.033 [−0.073, +0.003] |
| ResNet-50 | ABMIL + slide_norm − ABMIL | +0.039 ± 0.012 | 12/0/3 | 0.010 | 0.063 | +0.072 [+0.036, +0.113] |
| ResNet-50 | ABMIL + slide_norm − TransMIL | +0.030 ± 0.010 | 12/0/3 | 0.010 | 0.063 | +0.006 [−0.030, +0.043] |
| ResNet-50 | ABMIL + slide_norm − ASMIL | +0.313 ± 0.027 | 15/0/0 | <0.001 | 0.063 | +0.354 [+0.279, +0.431] |
| UNI | ours (full) − ASMIL | −0.003 ± 0.005 | 7/5/3 | 0.54 | 0.018 | +0.005 [−0.002, +0.018] |
| UNI | ours (full) − MaxMIL | −0.005 ± 0.006 | 2/6/7 | 0.17 | 0.018 | −0.000 [−0.003, +0.002] |
| UNI | ABMIL + slide_norm − ASMIL | −0.003 ± 0.003 | 8/3/4 | 0.94 | 0.017 | +0.004 [−0.007, +0.018] |
| UNI | MaxMIL − ASMIL | +0.002 ± 0.002 | 11/3/1 | 0.033 | 0.009 | +0.006 [−0.001, +0.018] |

**Does the difference exceed the fold variance?** Only the differences to ASMIL on ResNet-50 (+0.28 to +0.31)
are larger than the fold-to-fold std (0.06–0.08). The fold std, however, is mostly *shared* difficulty: a hard fold
is hard for every method, so it cancels in a paired comparison. The right yardstick for "is A better than B on
these data" is the spread of the paired differences, and by that ABMIL + slide_norm beats ABMIL and TransMIL on
ResNet-50 consistently (12 of 15 pairs, Δ ≈ 3 SE), although by less than one fold std; the pooled OOF difference to
TransMIL is not significant (CI includes 0) because TransMIL's fold-wise probabilities are less consistently
calibrated across folds. On UNI no comparison between ours, ASMIL, MaxMIL and ABMIL is resolved by our data: all
|Δ| ≤ 0.006, below both the fold std and 2 SE. A caveat on selection: ABMIL + slide_norm was picked as the best of
10 ablation variants on the same CV, so its 0.924 is slightly optimistic; the leaderboard is an independent check
(public 0.898 vs 0.836 for ABMIL and 0.863 for TransMIL, section 7), and so is leave-one-center-out (8.5).

### 8.5 Leave-one-center-out (H10)

Train on all training slides of one center, evaluate on the other center: 3 seeds, same budget, no other change
(`results/folds_loco.csv`; center 0 has 171 slides, 71 tumour; center 1 has 99 slides, 40 tumour). "In-distribution"
is the per-center OOF AUC of the stratified 5-fold CV. One caveat applies to the whole table. The model trained on
center 1 sees only 99 slides, against 216 in a 5-fold training split. So the c1 → c0 direction measures the center
shift and a smaller training set at once.

| encoder | method | 5-fold CV | train c1 → test c0 | in-distr. c0 | train c0 → test c1 | in-distr. c1 |
|---|---|---|---|---|---|---|
| ResNet-50 | ABMIL | 0.884 | 0.736 ± 0.004 | 0.838 | 0.817 ± 0.006 | 0.874 |
| ResNet-50 | ABMIL + slide_norm | 0.924 | 0.856 ± 0.014 | 0.908 | 0.844 ± 0.056 | 0.943 |
| ResNet-50 | ABMIL + global standardisation | 0.925 | **0.859 ± 0.007** | 0.920 | **0.851 ± 0.025** | 0.917 |
| ResNet-50 | ABMIL + per-patch LayerNorm | 0.926 | 0.795 ± 0.056 | 0.918 | 0.825 ± 0.011 | 0.906 |
| ResNet-50 | ours (full) | 0.892 | **0.869 ± 0.006** | 0.873 | 0.823 ± 0.070 | 0.907 |
| ResNet-50 | ours − slide_norm | 0.822 | 0.788 ± 0.008 | 0.841 | **0.858 ± 0.020** | 0.814 |
| ResNet-50 | TransMIL | 0.894 | 0.695 ± 0.093 | 0.875 | 0.832 ± 0.039 | 0.932 |
| ResNet-50 | CLAM-SB | 0.871 | 0.569 ± 0.061 | 0.840 | 0.659 ± 0.104 | 0.853 |
| ResNet-50 | DSMIL | 0.846 | 0.651 ± 0.069 | 0.831 | 0.600 ± 0.035 | 0.864 |
| ResNet-50 | MaxMIL | 0.657 | 0.716 ± 0.100 | 0.651 | 0.667 ± 0.006 | 0.684 |
| ResNet-50 | ASMIL | 0.611 | 0.496 ± 0.003 | 0.587 | 0.509 ± 0.005 | 0.514 |
| ResNet-50 | ASMIL + slide_norm | 0.865 | 0.713 ± 0.043 | 0.844 | 0.846 ± 0.016 | 0.871 |
| UNI | ABMIL | 0.991 | 0.981 ± 0.004 | 0.978 | 1.000 | 1.000 |
| UNI | ABMIL + slide_norm | 0.990 | 0.988 ± 0.011 | 0.984 | 1.000 | 1.000 |
| UNI | ABMIL + global standardisation | 0.992 | 0.990 ± 0.006 | 0.985 | 1.000 | 1.000 |
| UNI | ABMIL + per-patch LayerNorm | 0.992 | 0.979 ± 0.005 | 0.977 | 1.000 | 1.000 |
| UNI | ours (full) | 0.991 | 0.990 ± 0.005 | 0.985 | 1.000 | 0.993 |
| UNI | ours − slide_norm | 0.997 | 0.986 ± 0.003 | 0.993 | 1.000 | 1.000 |
| UNI | MaxMIL | 0.996 | **0.993 ± 0.000** | 0.992 | 1.000 | 1.000 |
| UNI | CLAM-SB | 0.991 | 0.980 ± 0.006 | 0.980 | 1.000 | 1.000 |
| UNI | TransMIL | 0.994 | 0.816 ± 0.061 | 0.988 | 0.942 ± 0.018 | 1.000 |
| UNI | DSMIL | 0.983 | 0.764 ± 0.120 | 0.990 | 0.985 ± 0.022 | 0.990 |
| UNI | ASMIL | 0.993 | 0.699 ± 0.056 | 0.980 | 0.979 ± 0.009 | 1.000 |
| UNI | ASMIL + slide_norm | 0.994 | 0.822 ± 0.090 | 0.982 | 0.998 ± 0.003 | 1.000 |

Paired by (seed, test center). The table gives Δ as mean ± std over the 3 seeds; w/t/l counts all 6 pairs.

| encoder | comparison | w/t/l | Δ test c0 | Δ test c1 |
|---|---|---|---|---|
| ResNet-50 | ABMIL + slide_norm − ABMIL | 5/0/1 | +0.120 ± 0.015 | +0.027 ± 0.056 |
| ResNet-50 | ours − (ours − slide_norm) | 4/0/2 | +0.082 ± 0.012 | −0.035 ± 0.051 |
| ResNet-50 | ABMIL + slide_norm − ABMIL + global std. | 3/0/3 | −0.003 ± 0.006 | −0.007 ± 0.035 |
| ResNet-50 | ABMIL + slide_norm − TransMIL | 5/0/1 | +0.161 ± 0.107 | +0.012 ± 0.073 |
| ResNet-50 | ASMIL + slide_norm − ASMIL | 6/0/0 | +0.217 ± 0.040 | +0.336 ± 0.015 |
| UNI | ABMIL + slide_norm − ABMIL | 3/2/1 | +0.007 ± 0.006 | 0.000 |
| UNI | ABMIL + slide_norm − TransMIL | 6/0/0 | +0.172 ± 0.053 | +0.057 ± 0.018 |
| UNI | ASMIL + slide_norm − ASMIL | 5/0/1 | +0.123 ± 0.113 | +0.019 ± 0.010 |

**H10 confirmed for ResNet-50 and in direction for UNI, but not for the stated reason.**
* *ResNet-50.* Per-slide standardisation raises the AUC on the unseen center by +0.12 when training on center 1
  (5 of 6 pairs better, a gain 8× its seed std). When training on center 0 the gain is +0.03, within the seed
  noise. Removing it from the full model costs 0.08 on center 0 and helps on center 1 (−0.035 ± 0.051). So the
  result is consistent only in the harder direction.
* *UNI.* The gain is +0.007 for ABMIL; center 1 is already at 1.000. For ASMIL it is +0.12, with a large spread.
* *The reason.* The hypothesis said slide_norm helps because it removes the center-specific offsets. But a
  *global* standardisation with the training center's statistics, which leaves the test center's offsets in place,
  does exactly as well (−0.003 ± 0.006). What helps under the center shift is the feature scale, as on the standard
  CV (section 8.7).

**Some models fail under the center shift, and CV does not show it.**
* *ResNet-50.* CLAM-SB and DSMIL drop from 0.87 / 0.85 to 0.61 / 0.63 and fall below MaxMIL. TransMIL drops to
  0.70 when training on center 1.
* *UNI.* ABMIL, CLAM-SB and MaxMIL stay ≥ 0.98 on the unseen center. TransMIL (0.82), DSMIL (0.76) and ASMIL (0.70)
  do not, although all three are ≥ 0.98 in the 5-fold CV.
* *Calibration.* Balanced accuracy at threshold 0.5 drops more than the AUC: UNI ASMIL has 0.52 on center 0. So
  even where the ranking survives, the probability scale does not transfer between centers.
* *A possible reason (observation, not tested).* The three UNI models that fail are the ones whose aggregator
  lets patches interact beyond a per-patch weight: self-attention in TransMIL, the distance to the critical
  instance in DSMIL, token cross-attention in ASMIL. That gives them more ways to use center-specific feature
  combinations.

**Consequence for the final submissions.** The 4-model ensemble `uni_ens4` contains TransMIL and ASMIL.
Rank-averaging its four runs on the leave-one-center-out predictions gives 0.942 on center 0, against 0.993 for
MaxMIL alone and 0.981 for ABMIL alone. We took the train/test shift of center 1 (section 2.2) to be a milder
version of this test. For UNI that is consistent with the public scores; for a standardised ResNet-50 MaxMIL it is
not (section 8.8). So the two final submissions should be `uni_maxmil` and `uni_abmil`: best and most robust both on CV and under
the center shift, and both at 1.000 on the public part. They should not be `uni_ens4`, whose CV advantage over
`uni_abmil` (0.003) is within the seed noise.

### 8.6 Why ASMIL fails on ResNet-50

| run | ResNet-50 CV AUC | UNI CV AUC |
|---|---|---|
| ASMIL (EMA anchor, as in the paper) | 0.611 ± 0.008 | 0.993 ± 0.002 |
| ASMIL, frozen anchor (as in the released code) | 0.609 ± 0.007 | 0.993 ± 0.002 |
| ASMIL, no distillation (`kd_weight 0`) | 0.610 ± 0.004 | 0.993 ± 0.001 |
| ASMIL + per-slide standardisation (`asmil_norm`, the slide_norm of our model) | 0.865 ± 0.003 | 0.994 ± 0.002 |
| ASMIL + per-patch LayerNorm (`asmil_ln`) | 0.848 ± 0.003 | not run |

**H14 rejected: the anchor is not the cause.** Without the distillation term ASMIL on ResNet-50 is exactly as bad,
and on UNI none of the three variants differs (the anchor neither helps nor hurts the AUC in our setting; its effect
is on attention stability, section 6.4).

**H15: the input scale.** ResNet-50 patch features (mean of post-ReLU layer-3 maps) have norm 2.3 and per-dimension
std 0.06; UNI features have norm 39 and std 1.2 (`results/cache/pooled_*.npz`). In ASMIL the features go through a
bias-free 1024 → 128 projection and then through the key/value projections of the token attention, whose biases
(≈ ±0.09 at initialisation) are larger than the patch-dependent part of the keys and values. The token attention is
therefore uniform and the pooled token features are nearly identical for every slide, so the classifier sees a
constant and the model stays at the constant solution (train AUC 0.5, train loss above the entropy of the labels for
30 epochs). A quick check on 64 random patches per slide (CPU, 15 epochs, all 270 training slides; it measures only
whether the model can fit the training set):

| ASMIL input | train AUC after 1 / 5 / 10 / 15 epochs | std of the slide logits |
|---|---|---|
| raw ResNet-50 features | 0.61 / 0.64 / 0.68 / 0.67 | 0.02 |
| per-slide standardisation | 0.74 / 0.85 / 0.95 / 1.00 | 3.7 |
| per-patch LayerNorm | 0.62 / 0.69 / 0.85 / 0.89 | 2.1 |
| (ABMIL, raw features) | 0.61 / 0.75 / 0.84 / 0.89 | 1.4 |

The raw-feature ASMIL outputs nearly the same logit for every slide (std 0.02), exactly as predicted; standardising
the input lets it fit. ABMIL starts from the same features but its gated tanh/sigmoid attention and a classifier
directly on the attention-pooled embedding escape the constant solution after ≈ 5 epochs (its train AUC is also
≈ 0.5 for the first 3–5 epochs, section 5).
**H15 confirmed by the full protocol.** We tested it with the same protocol as every other run (3 seeds × 5 folds, 30
epochs). The two ResNet-50 runs above were trained on Kaggle CPU sessions while the GPU queue was blocked, so they
can differ from a T4 run by about the seed noise. Standardising the input is enough for ASMIL to train:

| ResNet-50, vs plain ASMIL | Δ AUC ± SE (15 pairs) | w/t/l | OOF Δ [95 % CI] | balanced acc. | Brier | spec@sens95 |
|---|---|---|---|---|---|---|
| plain ASMIL | | | | 0.500 | 0.266 | 0.02 |
| + per-slide standardisation | +0.255 ± 0.026 | 15/0/0 | +0.289 [+0.208, +0.371] | 0.825 | 0.154 | 0.22 |
| + per-patch LayerNorm | +0.237 ± 0.019 | 15/0/0 | +0.266 [+0.186, +0.348] | 0.775 | 0.174 | 0.23 |

The pre-registered threshold was CV AUC ≥ 0.85. The per-slide variant meets it (0.865); the LayerNorm variant misses
it by 0.002, which is within one seed std. Balanced accuracy 0.50 means the model outputs one class for every slide;
standardisation removes that collapse. The mechanism is therefore the input scale, not the distillation loss.

The fixed ASMIL is still not a good ResNet-50 model. It stays below ABMIL with the same input fix (0.865 vs 0.924)
and below plain ABMIL (0.884). The scale explains why ASMIL fails on ResNet-50 features. It does not make ASMIL
better than ABMIL on them. On UNI, whose features already have unit-order scale, per-slide
standardisation changes nothing: 0.994 vs 0.993, Δ +0.000 ± 0.002, 7/4/4 pairs. This is the second half of the
prediction, and it holds. Under leave-one-center-out it does change UNI ASMIL (section 8.5).

### 8.7 Why slide_norm helps: the scale, not the center offsets (H16 rejected)

Per-slide standardisation does two things at once: it removes slide-level offsets (scanner, stain, batch) and it
rescales the features to unit variance. H16 predicted that the first matters. It was written after the ablation
and before these runs. Two controls on the same ABMIL separate the two effects:
* `abmil_gstd` standardises every dimension with the mean and std of all training patches of the fold. It fixes the
  scale and keeps the offsets.
* `abmil_ln` applies a per-patch LayerNorm. It fixes each patch's scale and keeps most of the offsets.

The 5-fold columns are paired over the 15 (seed, fold) pairs; the leave-one-center-out columns are from 8.5.

| ResNet-50 | CV AUC | Δ vs ABMIL | w/t/l | spec@sens95 | Brier | LOCO c1 → c0 | LOCO c0 → c1 |
|---|---|---|---|---|---|---|---|
| ABMIL (raw features) | 0.884 ± 0.005 | | | 0.14 | 0.124 | 0.736 | 0.817 |
| + per-slide standardisation | 0.924 ± 0.012 | +0.040 ± 0.012 | 12/0/3 | 0.53 | 0.115 | 0.856 | 0.844 |
| + global standardisation | 0.925 ± 0.004 | +0.041 ± 0.016 | 11/0/4 | 0.35 | 0.095 | 0.859 | 0.851 |
| + per-patch LayerNorm | 0.926 ± 0.007 | +0.042 ± 0.012 | 12/0/3 | 0.46 | 0.128 | 0.795 | 0.825 |

Per-slide − global: −0.001 ± 0.011 (7/0/8, CV) and −0.003 ± 0.006 (LOCO, test c0). Per-slide − LayerNorm: −0.002 ±
0.014 (9/0/6). On UNI all four differ by ≤ 0.002 (all |Δ| < 1 SE).

**H16 is rejected.** We pre-registered two predictions, and both failed:
* *First: both controls stay below 0.905.* They do not. Every way of putting the features on a unit scale recovers
  the full +0.04.
* *Second: slide_norm beats both controls under leave-one-center-out.* It does not beat global standardisation,
  which normalises the unseen center with the *other* center's statistics. Only LayerNorm is worse there (0.795 ±
  0.056 on center 0).

So the alternative we stated in advance holds: the gain is an optimisation effect of the input scale. It is the
same mechanism as H15 for ASMIL, only milder, because ABMIL escapes the near-constant start after a few epochs and
ASMIL does not. The higher specificity at 95 % sensitivity of the per-slide variant (0.53 vs 0.35) has a seed std
of 0.09, so we do not read it as a real difference.

**What this changes.**
* *Task 2.* The ResNet-50 MIL baselines (section 5) were trained on raw features with per-dimension std 0.06. Part
  of their gap to UNI, and the whole ASMIL failure, is an input-scaling problem, not a property of the aggregators.
  Section 8.8 re-runs all of them with standardised input.
* *Our method.* Its one useful component is, in effect, a preprocessing fix. Its stated reason (center invariance)
  is not supported: the center offsets do not hurt ABMIL once the scale is fixed. The per-slide form keeps one
  practical advantage: it needs no training statistics, so it applies unchanged to a new scan batch. But in our
  experiments global statistics transfer just as well.

### 8.8 Standardised input for every aggregator, a label-free threshold, robust ensembles (H17, H18)

H16 showed that the ResNet-50 gain of our method is an input-scale effect. The Task 2 aggregators had all been
trained on the raw features. H17 was written down before these runs. It tests every Task 2 aggregator with the
same global standardisation as `abmil_gstd`: an `InputStd` wrapper (`src/camil/models.py`) standardises each
dimension with the mean and std of the fold's training patches, and leaves the aggregator unchanged
(runs `<method>_gstd`).

| ResNet-50 | CV AUC raw → standardised | Δ (15 paired folds) | w/t/l | LOCO c1 → c0, raw → std | LOCO c0 → c1, raw → std | H17 prediction |
|---|---|---|---|---|---|---|
| MaxMIL | 0.657 → **0.935** | **+0.277 ± 0.025** | 15/0/0 | 0.716 → **0.890** | 0.667 → **0.911** | < +0.02: **rejected** |
| ABMIL (8.7) | 0.884 → 0.925 | +0.041 ± 0.016 | 11/0/4 | 0.736 → 0.859 | 0.817 → 0.851 | (H16) |
| CLAM-SB | 0.871 → 0.919 | +0.047 ± 0.018 | 12/0/3 | 0.569 → 0.856 | 0.659 → 0.861 | ≥ +0.02, LOCO ≥ +0.05: confirmed |
| DSMIL | 0.846 → 0.884 | +0.038 ± 0.017 | 11/0/4 | 0.651 → 0.671 | 0.600 → 0.849 | ≥ +0.02: confirmed; LOCO: one direction only |
| TransMIL | 0.894 → 0.883 | −0.010 ± 0.015 | 7/0/8 | 0.695 → 0.580 | 0.832 → 0.725 | ≥ +0.02: **rejected** |

Tables: `results/tables/task3.md` (paired comparisons, leave-one-center-out), `results/tables/summary.md`.

**H17 is rejected in two of its specific predictions, and its premise holds more strongly than we predicted.**
* *CLAM-SB and DSMIL* gain as predicted. Under leave-one-center-out, CLAM-SB recovers fully (+0.29 / +0.20, 6 of 6
  pairs). DSMIL recovers in one direction (+0.25) but not in the other (+0.02 ± 0.16).
* *MaxMIL* was predicted not to gain, because we blamed its failure on the max over noisy patch scores (section 5).
  It gains the most: +0.28 in 15 of 15 pairs. It becomes the best ResNet-50 model by CV (0.935) and under
  leave-one-center-out (0.890 / 0.911; +0.031 / +0.060 over standardised ABMIL, 6 of 6 pairs).
* *TransMIL* does not gain, and it loses 0.11 under leave-one-center-out. The ranking prediction fails too:
  standardised TransMIL is 0.042 ± 0.017 below standardised ABMIL (2/0/13).

**The mechanism is in the training curves.** On raw features MaxMIL underfits: its train AUC is 0.73 after 30
epochs. CLAM-SB and DSMIL are still at train AUC 0.50–0.53 after 4 epochs. With standardised input all three reach train
AUC ≥ 0.99 by epoch 20. TransMIL is the only Task 2 aggregator that fits the raw features (train AUC
1.00 by epoch 19). Its input layer and the LayerNorms of its transformer layers absorb the scale. Standardised input
only makes it fit faster (train loss ≈ 0 by epoch 9), and it overfits more. So the ResNet-50 ranking of Task 2
(TransMIL first, MaxMIL last) mostly ranks how each aggregator copes with unscaled input. With the scale fixed, the
order is MaxMIL 0.935, ABMIL 0.925, CLAM-SB 0.919, DSMIL 0.884, TransMIL 0.883. The UNI features already have a
usable scale, which is why the six methods were equal there.

**The public score disagrees with CV for MaxMIL, and the reason is the new test scan batch.** Standardised MaxMIL
scored 0.818 on the public part (CV 0.948 as submitted), below standardised ABMIL (0.925). 38 slides are few, so
we looked at all 129 test slides through pseudo-labels: the UNI models (mean of MaxMIL and ABMIL, both public
1.000) label 47 test slides tumour, and only 4 slides have a UNI score between 0.2 and 0.8. This proxy agrees with
the public AUC over the 9 ResNet-50 submissions (Spearman 0.93). It is a diagnostic, not ground truth, and we did
not use it to choose submissions (`python scripts/report.py pseudo`, `results/tables/test_pseudo.md`):

| ResNet-50 | test center 0 (training distribution) | test center 1 (new scan batch) | all 129 | public |
|---|---|---|---|---|
| ABMIL, raw | 0.848 | 0.815 | 0.817 | 0.836 |
| TransMIL, raw | 0.844 | 0.856 | 0.842 | 0.863 |
| ABMIL, per-slide std | 0.934 | 0.895 | 0.908 | 0.898 |
| ABMIL, global std | 0.926 | 0.883 | 0.906 | 0.925 |
| MaxMIL, global std | 0.951 | 0.797 | 0.881 | 0.818 |
| CLAM-SB, global std | 0.925 | 0.872 | 0.901 | |
| DSMIL, global std | 0.935 | 0.848 | 0.901 | |
| TransMIL, global std | 0.836 | 0.785 | 0.809 | |
| ABMIL per-slide + global (ensemble) | 0.939 | **0.901** | **0.917** | **0.952** |
| MaxMIL + ABMIL per-slide (ensemble) | **0.959** | 0.850 | 0.903 | 0.889 |

* *Test center 0* comes from the training distribution (section 2.2). There the ranking is the CV ranking, and
  standardised MaxMIL is the best single model.
* *Test center 1* is a new scan batch (train-vs-test adversarial AUC 0.96–0.99). Every model loses sensitivity
  there. Standardised MaxMIL calls 54 % of the pseudo-positive center-1 test slides tumour at 0.5, against 80 % of
  the center-1 tumour slides in its OOF predictions. MaxMIL also loses most of its ranking (0.951 → 0.797), ABMIL
  much less (0.934 → 0.895).
* *A plausible reason (not tested):* a MaxMIL slide score is one patch's score, so a batch shift of the tumour
  patch features moves it directly. Attention pooling averages over many tumour patches.
* *What validation missed:* neither of our validation schemes contains this shift. Leave-one-center-out tests a
  new hospital, not a new scan batch of a known one. MaxMIL is robust to the first and not to the second. We had
  assumed in 8.5 that the test shift is a milder version of leave-one-center-out; for this model it is not.
  Section 2.2 warned that no CV on the training slides can measure performance on the center-1 test slides. This
  is the first model where that matters.

**H18: a label-free threshold for the new center (partly confirmed).** Under leave-one-center-out the ranking often
transfers but the 0.5 threshold does not. UNI ASMIL, for example, calls 96 % of the unseen center's slides tumour.
H18 proposed a correction that needs no labels from the new center: set the threshold at the quantile of the
new center's scores that gives the training prevalence as its positive rate. Evaluated on all 28 runs with
leave-one-center-out predictions, 3 seeds, both directions (`results/tables/loco_calibration.md`):

| | mean gain in balanced accuracy over 0.5 | worst (run, center), mean of 3 seeds | best (run, center) |
|---|---|---|---|
| ResNet-50 | +0.021 | −0.046 (ABMIL, test c0) | +0.086 (ASMIL standardised, c0) |
| UNI | +0.028 | −0.011 (DSMIL, c1) | +0.190 (ASMIL standardised, c0) |

* *First prediction (the mean rises): confirmed* on both encoders.
* *Second prediction (no run loses more than 0.02): rejected.* Five ResNet-50 (run, center) cells lose 0.025–0.046.
* *When it helps* (post hoc, not pre-registered): the gain grows with the miscalibration of the 0.5 threshold.
  Where the positive rate at 0.5 is within 0.1 of the prevalence, the mean gain is +0.006 (range −0.040 to
  +0.068, 26 cells). Where it is off by more than 0.2, the mean gain is +0.057 (20 cells). Correlation 0.63.
  So the correction is a repair for models whose output scale has drifted, not a default. It also assumes that the
  new center has the training prevalence, which a real deployment cannot check without labels. The AUC is
  unchanged by any threshold, so the leaderboard is not affected.

**Ensembles restricted to center-robust models.** Candidates were scored on the OOF CV and on both
leave-one-center-out directions (`results/tables/ensembles.md`, rank average of the members, as submitted):

| encoder | ensemble | CV AUC (OOF) | LOCO test c0 | LOCO test c1 | public |
|---|---|---|---|---|---|
| UNI | MaxMIL | 0.994 | 0.993 | 1.000 | 1.000 |
| UNI | MaxMIL + ABMIL | 0.992 | 0.989 | 1.000 | (both 1.000 alone) |
| UNI | MaxMIL + TransMIL + ASMIL + ABMIL | 0.993 | 0.942 | 0.996 | 1.000 |
| ResNet-50 | ABMIL per-slide std | 0.928 | 0.856 | 0.844 | 0.898 |
| ResNet-50 | ABMIL global std | 0.922 | 0.859 | 0.851 | 0.925 |
| ResNet-50 | ABMIL per-slide + global std | 0.936 | 0.869 | 0.882 | **0.952** |
| ResNet-50 | + ABMIL LayerNorm | 0.938 | 0.856 | 0.866 | |
| ResNet-50 | MaxMIL global std | 0.948 | **0.890** | 0.911 | 0.818 |
| ResNet-50 | MaxMIL global std + ABMIL per-slide std | **0.951** | 0.889 | **0.916** | 0.889 |

* *UNI:* no ensemble beats MaxMIL alone. Adding the center-sensitive members (TransMIL, ASMIL) costs 0.05 on
  center 0.
* *ResNet-50:* by CV and leave-one-center-out the MaxMIL pair would be chosen. The test-batch shift above reverses
  that: on the public part and on the pseudo-labelled test set the pair of standardised ABMILs is best (public
  0.952, the best ResNet-50 submission; the best Task 2 method, TransMIL, scored 0.863). We recommend this pair as
  the ResNet-50 model. It was chosen by CV and LOCO among the ABMIL candidates before MaxMIL was trained, so the
  later evidence did not select it.
* *Why the ABMIL pair works:* not because of more members. The three seeds of one variant agree closely (rank
  correlation of the OOF predictions 0.90–0.96), the two variants much less (0.73–0.78). Two models of different
  variants give an OOF AUC of 0.927–0.935, two seeds of the same variant 0.920–0.929.
* *Caveat:* the pair was chosen among the candidates by CV, so its CV is optimistic by the selection. The public
  score is an independent check, but on 38 slides.

## 9. Conclusions

1. **The encoder decides most of the result.** With UNI features every MIL method reaches CV AUC 0.983–0.996 and
   the methods are within 0.013 of each other. With ImageNet ResNet-50 features they span 0.61–0.89. The weakest UNI
   MIL method beats the best ResNet-50 one by 0.09.
2. **The best models.**
   * *UNI:* MaxMIL (CV 0.996, 0.993 / 1.000 on the unseen center, public 1.000). This is the standard MIL
     assumption taken literally, and it works because UNI's patch scores are almost noise-free.
   * *ResNet-50:* the rank-average of ABMIL with per-slide and with global standardisation (CV 0.936, 0.87 / 0.88
     on the unseen center, public 0.952 against 0.863 for the best Task 2 method, TransMIL). Standardised MaxMIL is
     better by CV (0.935 vs 0.925) and on the unseen center, but not on the new test scan batch (section 8.8).
3. **Our modification: one component works, and for a simpler reason than we proposed.**
   * *The full model* (slide_norm + spatial context + top-k branch + patch dropout) is not better than the best
     Task 2 method (ResNet-50: −0.002 ± 0.012 vs TransMIL; UNI: no difference to any method).
   * *The ablation* shows one helpful component, slide_norm (+0.040 ± 0.012 over ABMIL on ResNet-50, 12 of 15
     paired folds). The spatial convolution hurts (−0.016 alone, +0.028 when it is removed from the full model),
     the top-k branch is unstable, and patch dropout is neutral.
   * *The reason:* the controls of H16 show that any input standardisation gives the same gain. So the gain comes
     from the feature scale (ResNet-50 per-dimension std 0.06), not from removing center offsets.
4. **ASMIL.** It does not train on raw ResNet-50 features (0.61). The cause is the same input scale, not its anchor
   distillation: H14 is rejected and H15 confirmed, 0.611 → 0.865 with standardised input. On UNI it equals the
   other methods (0.993). Our model beats it only on ResNet-50 (+0.28, 15 of 15 folds), and only because of the
   input scale.
5. **Most of the Task 2 ranking on ResNet-50 is the input scale (H17).** With standardised input MaxMIL goes from
   last to first (0.657 → 0.935, 15 of 15 paired folds), CLAM-SB and DSMIL gain 0.04–0.05, and CLAM-SB's failure
   under the center shift disappears (0.57 / 0.66 → 0.86 / 0.86). TransMIL, the only aggregator that already fit
   the raw features, does not gain. Our pre-registered predictions for MaxMIL and TransMIL were wrong.
6. **Fold variance vs method differences.** The fold-to-fold std (0.05–0.08 on ResNet-50, 0.01–0.02 on UNI) is
   larger than almost every difference between methods. Only the ASMIL gap on ResNet-50 exceeds it. Most of the
   fold std is shared difficulty that cancels in a paired comparison, so we judge differences by the paired
   (seed, fold) spread. By that yardstick, input standardisation is a real ResNet-50 gain. No difference between
   UNI methods is resolved by 270 training slides.
7. **What the standard CV does not show.** Leave-one-center-out reveals failures that the stratified CV hides:
   * *ResNet-50:* CLAM-SB and DSMIL drop to 0.61–0.63.
   * *UNI:* TransMIL, DSMIL and ASMIL drop to 0.70–0.82 on the unseen center.
   * *Calibration:* probabilities do not transfer between centers even where the ranking does.

   * *A new scan batch:* standardised ResNet-50 MaxMIL is robust to a new center but not to the new center-1 scan
     batch of the test set (0.95 on test center 0, 0.80 on test center 1, judged by UNI pseudo-labels). Neither
     validation scheme contains that shift.
   * *A label-free threshold:* setting the threshold so that the new center's positive rate equals the training
     prevalence raises the mean balanced accuracy (+0.02 / +0.03) but lowers it by up to 0.05 for well-calibrated
     models (H18 partly confirmed). It is a repair for a drifted output scale, not a default.

   Robustness to the center shift changed our final submissions from the 4-model ensemble to MaxMIL + ABMIL.
8. **The leaderboard.** CV and public AUC mostly agree (Spearman 0.86 over 14 submissions; public is 0.03 below CV
   on average), with one large exception, standardised ResNet-50 MaxMIL (section 8.8). The public part is saturated
   for UNI (every submission 1.000), so it cannot select among the models that matter.

**Limitations.**
* *Data.* 270 training slides from two centers.
* *Leave-one-center-out.* In the c1 → c0 direction it confounds the center shift with a smaller training set.
* *Attention.* It was checked against annotations on only three tumour slides.
* *Hyperparameters.* No method was tuned beyond its paper defaults; the shared budget was 30 epochs, fixed from
  one timing fold.
* *Test shift.* The new scan batch of center 1 in the test set is a shift that none of our validation schemes
  contains. We see it only through 38 public slides and pseudo-labels from the UNI models.

**Next steps.**
* A validation split that holds out one of the two scanner calibrations of center 1 (section 2.2), so that a
  scan-batch shift can be measured before submitting. Its label rates differ (16 % vs 61 %), so it needs
  per-split AUC, not accuracy.
* Feature-level batch correction (for example per-batch standardisation) as a fix for that shift, tested on such a
  split.
* For a deployed model: a threshold set from a few labelled slides of the new center, since the label-free
  correction of H18 is not safe for every model.

## 10. Failed ideas and surprises

* **ASMIL does not train on ResNet-50 features** within the shared budget (CV AUC 0.61, train AUC ≈ 0.5 for 30
  epochs), while it is among the best on UNI. Not the distillation (H14 rejected), but the feature scale (section 8.6): with
  standardised input the same ASMIL reaches 0.865 (H15 confirmed), still below ABMIL.
* **MaxMIL on ResNet-50** (0.66): we blamed the max over noisy patch scores. Wrong twice over. The cause was the
  input scale (0.935 with standardised input, H17), and we had predicted in advance that standardisation would not
  help it. Then the fixed MaxMIL, best by CV and under leave-one-center-out, scored 0.818 on the public part
  because it does not transfer to the new test scan batch (section 8.8).
* **Standardised input does not help TransMIL** (0.894 → 0.883, and −0.11 under leave-one-center-out). It is the
  only aggregator that already fit the raw features; standardisation makes it overfit faster.
* **H18: the label-free threshold is not safe for every model.** It helps models whose 0.5 threshold has drifted
  (UNI ASMIL 0.52 → 0.68 balanced accuracy) and hurts some well-calibrated ones by up to 0.05.
* **Fixed pooling + MLP is worse than + LR** on ResNet-50 (mean 0.74 vs 0.77): with 216 training slides per fold a
  1024 → 256 MLP overfits the pooled vector.
* **H3 rejected:** we expected UNI to be more stain-invariant than ResNet-50; both separate the centers perfectly and
  UNI even more strongly (standardised mean difference 1.64 vs 1.18).
* **H8 (dilution) rejected:** false negatives are small bags with diffuse attention, not large bags.
* **H16 rejected: our one working component works for a simpler reason than we proposed.** Per-slide
  standardisation was motivated by the scanner shift. But a global standardisation, and even a per-patch LayerNorm,
  gives the same +0.04 on ResNet-50, and the global one is as robust to a new center (section 8.7).
* **Methods that look equal in CV fail under a center shift.**
  * *ResNet-50:* CLAM-SB (0.87 CV) and DSMIL (0.85) drop to 0.61–0.63 on the unseen center, below MaxMIL.
  * *UNI:* TransMIL, DSMIL and ASMIL (≥ 0.98 CV) drop to 0.70–0.82 on center 0, while ABMIL, CLAM-SB and MaxMIL stay
    ≥ 0.98 (section 8.5).
* **The spatial context component hurts.** We expected neighbourhood smoothing to suppress isolated false-positive
  patches. Instead it costs 0.016–0.028 AUC on ResNet-50 and does not reduce false positives (H12).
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
uv run pytest -q                        # model / pipeline tests (23)
```

Training runs on Kaggle GPUs (2× T4) where the competition files are mounted; `remote/kaggle.py` zips `src/`,
`scripts/`, `config.yaml` and the fold file into a notebook, runs one command list per GPU and pulls `results/`
back:

```bash
python remote/kaggle.py push grid1 --gpu0 "python scripts/run_cv.py --encoder resnet50 --runs abmil" \
                                   --gpu1 "python scripts/run_cv.py --encoder uni --runs abmil"
python remote/kaggle.py wait grid1 && python remote/kaggle.py pull grid1
```

`--cpu` runs the same notebook on a CPU machine; it is about 11× slower than a T4 and was used for the two ResNet-50
ASMIL normalisation runs while the GPU queue was blocked. `--timeout SECONDS` caps the session.
`status NAME --delete` deletes a notebook; the API offers no other way to cancel a queued session.
A run split by seed over several notebooks is merged with `python scripts/merge_runs.py <encoder>/<run> <dirs...>`.

**Reproducibility check.** 18 runs (9 methods × 2 encoders) were accidentally trained twice on the stratified folds
in separate T4 sessions (kept in `results/runs_rerun/`). All 270 (seed, fold) AUCs are identical to those in
`results/runs/`, so a T4 run is reproducible from `config.yaml` and the seed.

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
| Task 3 tables (ablation, paired comparisons, leave-one-center-out, ASMIL diagnostics) | `python scripts/report.py task3` |
| section 8.8: label-free threshold, ensemble candidates, test pseudo-labels | `python scripts/report.py calib|ens|pseudo` |
| submissions | `python scripts/submit.py both uni/maxmil --name uni_maxmil`, `python scripts/submit.py scores` |
