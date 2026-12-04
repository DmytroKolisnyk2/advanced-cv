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
