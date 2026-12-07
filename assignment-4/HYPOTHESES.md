# Hypotheses log

Each hypothesis is written down (and committed) before the experiment that tests it. The outcome is added
afterwards, without editing the original statement.

## Block 1 — data and encoders (written before any model was trained)

**H1. UNI features beat ResNet-50 features for every aggregator, by a wide margin (≥ 0.05 CV AUC).**
UNI was trained with DINOv2 on ~100M histology patches; ImageNet ResNet-50 truncated after layer 3 describes
textures that are not specific to tumour cells. Expected: UNI ≥ 0.93 CV AUC with attention MIL, ResNet-50
around 0.80–0.88.

**H2. The encoder matters more than the aggregator.** The spread between aggregators on one encoder will be
smaller than the gap between encoders for the same aggregator.

**H3. The two centers are separable from ResNet-50 features much more easily than from UNI features.**
Scanner and stain differences change colour and texture statistics; ImageNet features keep them, a
pathology-pretrained encoder with stain augmentation should suppress part of them. Test: a center classifier on
slide-mean features (CV AUC), center silhouette on the EDA slides.

**H4. Bag size is not a useful shortcut.** Tumour and normal slides should have similar bag-size
distributions within a center; AUC of n_patches as a label score close to 0.5.

## Block 2 — aggregators (written before any model was trained)

**H5. With UNI, plain instance-level max-pooling (MaxMIL) is already competitive with attention MIL.**
If tumour patches are linearly separable in UNI space, the standard MIL assumption "a slide is positive iff one
patch is" is directly learnable, and max-pooling does not dilute small metastases. With ResNet-50, max-pooling
should be worse (noisy patch scores, a single false-positive patch flips a normal slide).

**H6. Mean-pooling baselines are weak for small metastases.** A metastasis covering < 1 % of a slide barely
moves the mean feature; mean-pool + LR should be clearly below attention MIL, max-pool + LR in between.

**H7. TransMIL overfits on 216 training slides per fold** and does not beat ABMIL; its square token layout in
bag order is not a real spatial neighbourhood, so PPEG adds little.

**H8. False negatives concentrate on large bags with small tumours** (attention dilution: the softmax weight of
a fixed tumour region falls as the number of normal patches grows, Exercise 1), and false positives on
slides with high attention concentration on a few patches (artefacts).

**H9. The public leaderboard (38 slides) correlates weakly with CV.** With ~15 positive slides in the public
part, one slide changes the public AUC by up to ~0.03; CV over 270 slides should be the better predictor of the
private score.

## Outcomes of blocks 1–2 (added after the Task 2 grid, statements above unchanged)

- **H1 confirmed.** UNI 0.983–0.996 vs ResNet-50 0.61–0.89 CV AUC (gap 0.10–0.38).
- **H2 confirmed.** Spread between MIL aggregators: UNI 0.013, ResNet-50 0.28; encoder gap ≥ 0.10 for every aggregator.
- **H3 rejected.** Both encoders separate the two centers perfectly (slide-mean and patch-level center AUC 1.00);
  UNI has an even larger standardised mean difference (1.64 vs 1.18). Unexpected: center 1 consists of two scanner
  calibrations (patch side 564.11 / 565.57 level-0 px) whose label rates differ (16 % vs 61 % tumour), and the
  center-1 *test* slides are a separate batch (train-vs-test AUC 0.99–1.00 within the same calibration).
- **H4 partly rejected.** Bag size alone gives AUC 0.60 (0.67 in center 0, 0.52 in center 1).
- **H5 confirmed for UNI, strongly for ResNet-50.** MaxMIL is the best UNI method (0.996) and the worst ResNet-50
  MIL method (0.66).
- **H6 confirmed.** Mean-pool + LR 0.77 / 0.80, max-pool + LR 0.79 / 0.87, attention MIL 0.88 / 0.99.
- **H7 rejected.** TransMIL is the best ResNet-50 method (0.894) and second on UNI (0.994), at 20x the cost of ABMIL.
- **H8 rejected for the dilution part, confirmed for the concentration part.** False negatives have *smaller* bags
  than true positives (median 4.9k vs 8.2k patches on UNI; p = 0.003 for ResNet-50 ABMIL) and, with ResNet-50,
  *diffuse* attention (entropy 0.62 vs 0.28 for TP): the model does not find the tumour. False positives have very
  concentrated attention (UNI ABMIL entropy 0.17 vs 0.73 for true negatives). All UNI errors are in center 0.
- **ASMIL (not hypothesised):** collapses on ResNet-50 (0.61, train AUC ≈ 0.5 for 30 epochs: it does not fit).

## Block 3 — our modification (written before the Task 3 runs)

Failure modes from Tasks 1–2 and the component aimed at each:

| failure mode (evidence) | component |
|---|---|
| scanner/batch shift: centers and the center-1 test batch perfectly separable; per-slide standardisation removes the center signal at patch level (AUC 1.00 → 0.50) | **slide_norm**: standardise features within each slide |
| ResNet-50 false negatives: tumour not found, diffuse attention, smaller bags | **topk**: top-k instance branch (bag-size invariant, max-like) |
| false positives with attention concentrated on a few patches (artefacts) | **spatial**: context from tissue neighbours on the real grid; **patch_drop**: random patch removal |

**H10. slide_norm improves leave-one-center-out AUC** (train on one center, test on the other) for both encoders,
because the classifier can no longer rely on center-specific feature offsets; on the standard CV it costs at most
0.005 AUC on UNI (where in-distribution CV is saturated) and helps on ResNet-50 (stain differences dominate
ImageNet features).

**H11. topk reduces ResNet-50 false negatives** (higher sensitivity at the same specificity, better PR-AUC) and
improves CV AUC on ResNet-50 over ABMIL by ≥ 0.01; on UNI it is neutral (MaxMIL already works there).

**H12. spatial and patch_drop reduce false positives and raise attention entropy of negatives**; their effect on
CV AUC is within the fold-to-fold noise (±0.01 on UNI, ±0.05 on ResNet-50).

**H13. The full model beats ASMIL on both encoders** (ASMIL fails on ResNet-50), but on UNI no difference larger
than the fold-to-fold std will be found: UNI CV is saturated (≥ 0.99), so the comparison is decided by
ResNet-50, by leave-one-center-out, and by calibration (Brier/NLL).

**H14. ASMIL's collapse on ResNet-50 comes from the attention distillation:** without the KD term (kd_weight 0)
it trains like ABMIL. The frozen-anchor variant (as in the released code) behaves like ASMIL.

### First Block 3 result and a new hypothesis (written before the runs that test it)

**H14 rejected.** Without the distillation term ASMIL on ResNet-50 is exactly as bad (`asmil_no_kd` CV AUC
0.610 ± 0.005 vs 0.611 ± 0.008); train AUC stays at 0.5 for 30 epochs in both. The anchor is not the cause.

**H15. ASMIL fails on ResNet-50 because of the scale of the input features, not because of its loss.** ResNet-50
patch features (mean of post-ReLU layer-3 maps) have norm 2.3 and per-dimension std 0.06; UNI features have norm 39
and std 1.2. In ASMIL the features go through a bias-free 1024 → 128 projection and then through the key/value
projections of the token attention, whose biases (≈ ±0.09 at initialisation) are larger than the patch-dependent
part of the keys and values. The attention is therefore uniform and the pooled token features are almost the same
for every slide, so the classifier sees a constant and stays at the constant solution. ABMIL has the same input but
its gated tanh/sigmoid attention and a direct classifier on the pooled embedding escape after ≈ 5 epochs (its train
AUC is also ≈ 0.5 for the first 3–5 epochs). Prediction: standardising the input, either per slide (`asmil_norm`,
the slide_norm component of our model) or with a per-patch LayerNorm (`asmil_ln`), makes ASMIL train on ResNet-50
to a CV AUC ≥ 0.85; on UNI it changes the CV AUC by less than the fold std.

### Why does slide_norm help on ResNet-50? (written after the Task 3 ablation, before the runs that test it)

Ablation result that prompted this: ABMIL + slide_norm 0.924 vs ABMIL 0.884 on ResNet-50 (12 of 15 paired folds
better), no effect on UNI (0.990 vs 0.991). Per-slide standardisation changes two things at once: (a) it removes
slide-level offsets of the features (scanner, stain, batch: the center becomes unpredictable at patch level), and
(b) it rescales the features to unit variance (ResNet-50 features have per-dimension std 0.06, UNI 1.2).

**H16. The ResNet-50 gain of slide_norm comes mostly from removing slide-level offsets (a), not from the scale
(b).** Controls with the same ABMIL: `abmil_gstd` (standardise each dimension with the mean/std of all training
patches of the fold: fixes the scale, keeps the offsets) and `abmil_ln` (per-patch LayerNorm: fixes the scale of
each patch, keeps most of the offsets). Prediction: both stay below 0.905 on ResNet-50, i.e. recover less than
half of the +0.04; under leave-one-center-out, slide_norm is better than both. If instead `abmil_gstd` reaches
≈ 0.92, the gain is an optimisation (scale) effect, the same mechanism as H15 for ASMIL.

## Outcomes of Block 3

* **H11 rejected.** The top-k branch does not reduce ResNet-50 false negatives (40 vs 35 for ABMIL) and lowers the
  CV AUC (0.873 vs 0.884, 5× the seed std); on UNI it is neutral to slightly positive (+0.005), as predicted.
* **H12 half right.** spatial raises the attention entropy of normal slides (0.66 → 0.88 on ResNet-50) but does not
  reduce false positives (9 vs 6), and its cost on CV AUC is larger than "within noise" on ResNet-50 (−0.016 alone;
  removing it from the full model +0.028 in 14 of 15 paired folds). patch_drop: neutral, as predicted.
* **H13 partly confirmed.** The full model beats ASMIL on ResNet-50 by +0.28 (15 of 15 folds) and does not differ
  from it on UNI (−0.003 ± 0.005), as predicted. But the full model only matches the best Task 2 method on ResNet-50
  (TransMIL, −0.002 ± 0.012). The component that works, slide_norm, alone on top of ABMIL beats TransMIL by
  +0.030 ± 0.010 (12 of 15 folds), and is the best ResNet-50 model of the study (public LB 0.898 vs 0.863).
* **H15 confirmed** (full protocol, 3 seeds × 5 folds). Standardising ASMIL's input makes it train on ResNet-50:
  per-slide standardisation 0.611 → 0.865 (+0.255 ± 0.026, 15 of 15 paired folds), per-patch LayerNorm → 0.848
  (+0.237 ± 0.019, 15/15). The threshold ≥ 0.85 is met by the first and missed by 0.002 (within one seed std) by
  the second. Balanced accuracy rises from 0.50 (constant output) to 0.83 / 0.78. The fixed ASMIL is still below
  ABMIL (0.884) and ABMIL + slide_norm (0.924).
* **H10 confirmed for ResNet-50 and in direction for UNI, but the stated reason is wrong** (leave-one-center-out,
  3 seeds).
  * *ResNet-50:* slide_norm raises the AUC on the unseen center by +0.120 ± 0.015 when training on center 1 and by
    +0.027 ± 0.056 when training on center 0 (ABMIL; 5 of 6 pairs).
  * *UNI:* +0.007 for ABMIL and +0.12 for ASMIL on center 0; center 1 is at 1.000 either way.
  * *The reason:* a global standardisation with the training center's statistics, which keeps the offsets, does as
    well (−0.003 ± 0.006). So the gain is not "the classifier can no longer use the center offsets" (see H16).
  * *The standard-CV part of H10 holds:* slide_norm costs nothing on UNI (−0.001) and helps on ResNet-50 (+0.040).
* **H16 rejected.** Both controls recover the full gain on ResNet-50: global standardisation 0.925 (+0.041 ± 0.016)
  and per-patch LayerNorm 0.926 (+0.042 ± 0.012), against 0.924 for slide_norm; per-slide − global = −0.001 ± 0.011.
  Under leave-one-center-out, global standardisation equals slide_norm (0.859 / 0.851 vs 0.856 / 0.844); only
  LayerNorm is worse on center 0 (0.795). This is the alternative stated in advance: the gain is an optimisation
  effect of the input scale (ResNet-50 per-dimension std 0.06), the same mechanism as H15 for ASMIL. On UNI all
  variants are within 0.002.
* **Not pre-registered (observation).** Under leave-one-center-out, CLAM-SB and DSMIL collapse on ResNet-50 (0.61 /
  0.63 vs 0.87 / 0.85 in CV). On UNI, TransMIL, DSMIL and ASMIL lose 0.17–0.29 on center 0, while ABMIL, CLAM-SB and
  MaxMIL stay ≥ 0.98.

## Block 4: input standardisation for every aggregator (written before the runs that test it)

H16 was rejected: on ResNet-50 the gain of slide_norm (+0.04 for ABMIL) comes from the feature scale. The Task 2
aggregators were all trained on the raw ResNet-50 features (per-dimension std 0.06). Runs `<method>_gstd`
standardise every dimension with the mean and std of the training patches of the fold, in front of an unchanged
aggregator.

**H17. Input standardisation lifts the ResNet-50 aggregators that pool over many patches, and the center-shift
failures of CLAM-SB and DSMIL are partly a scale effect.**
* *Prediction for CV:* TransMIL, CLAM-SB and DSMIL each gain ≥ +0.02 CV AUC on ResNet-50. MaxMIL gains < 0.02,
  because its failure is the max over noisy patch scores (one false-positive patch decides a normal slide), not
  the scale.
* *Prediction under leave-one-center-out:* CLAM-SB and DSMIL gain ≥ +0.05 (they are at 0.61 / 0.63 now).
* *Prediction for the ranking:* standardised TransMIL is still within ±0.02 of standardised ABMIL (0.925), so the
  aggregator matters less than the input once the scale is fixed.

**H18 (calibration under the center shift, no new training).** At threshold 0.5 the balanced accuracy on the
unseen center is far below what the AUC allows (UNI ASMIL: AUC 0.70, balanced accuracy 0.52). A label-free
correction on the test center fixes most of this: shift the threshold so that the predicted positive rate on the
test center equals the training prevalence (≈ 0.41). Prediction: this raises the mean leave-one-center-out
balanced accuracy over all runs, and it does not lower it for any run by more than 0.02.

## Outcomes of Block 4

* **H17 rejected as stated; its premise confirmed more strongly than predicted** (README 8.8).
  * CLAM-SB +0.047 ± 0.018 (12/0/3) and DSMIL +0.038 ± 0.017 (11/0/4) on the 5-fold CV: as predicted.
  * MaxMIL +0.277 ± 0.025 (15/0/0, 0.657 → 0.935): the prediction "< 0.02" failed. Its failure was not the max over
    noisy patch scores. Raw-feature MaxMIL underfits (train AUC 0.73 after 30 epochs).
  * TransMIL −0.010 ± 0.015 (7/0/8): the prediction "≥ +0.02" failed. It is the only aggregator that already fit
    the raw features.
  * Leave-one-center-out: CLAM-SB +0.29 / +0.20 (6/0/0), as predicted. DSMIL +0.02 ± 0.16 (test c0) and +0.25
    (test c1): only one direction.
  * Ranking: standardised TransMIL is 0.042 ± 0.017 below standardised ABMIL (2/0/13), outside the predicted ±0.02.
  * Not predicted: standardised MaxMIL is the best ResNet-50 model by CV and under leave-one-center-out, but scores
    0.818 on the public part. Pseudo-labels from the UNI models put its loss on the center-1 test slides, a scan
    batch that no training slide shares (0.951 on test center 0, 0.797 on test center 1).
* **H18 partly confirmed.** The prior-matched threshold raises the mean leave-one-center-out balanced accuracy
  (+0.021 ResNet-50, +0.028 UNI, 56 (run, center) cells). The second prediction fails: five ResNet-50 cells lose
  0.025–0.046 (ABMIL, ABMIL LayerNorm, ours on test c0; ABMIL global std, ours − slide_norm on test c1). Post hoc:
  the gain grows with the miscalibration of the 0.5 threshold (correlation 0.63).
