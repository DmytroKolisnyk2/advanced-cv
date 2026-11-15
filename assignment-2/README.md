# AI401 Assignment 2: active learning for semantic segmentation (Pascal VOC 2012)

Which VOC images should we pay to annotate when the masks are hidden behind an oracle and the budget is
21 to 672 images? Frozen self-supervised ViT-S encoders (DINOv2, DINOv3, DINO) give the features, a linear head
on patch tokens is the task model, and six selection strategies plus three optional baselines compete on the
same budget schedule.

## Summary

| | DINOv2 ViT-S/14 | DINOv3 ViT-S/16 | DINO ViT-S/16 |
|---|---|---|---|
| Full train split (1464 images), mIoU | 79.0 | 80.1 | 48.4 |
| Random, AUBC (21–672 images) | 55.2 | 54.0 | 27.5 |
| Best AUBC gain over Random | UHerding (entropy) +5.7 | BADGE +5.1, UHerding (entropy) +4.7 | MaxHerding +1.1 |

- **Low budget (21–42 images): coverage wins.** MaxHerding is +9 to +10 mIoU points over Random at 42 images. Uncertainty top-B gets only +2 to +3.
- **Mid budget (84–168): UHerding wins** on DINOv2 (+10.2 and +6.4 points); on DINOv3 it is close to the leader, BADGE. Random needs about
  1.5× more images to match it.
- **High budget (336–672): Random is as good as anything.** The coverage-vs-uncertainty crossover is between 336 and 672 images;
  MaxHerding ends below Random.
- **UHerding has the best or near-best AUBC.** It beats both of its parents over the whole schedule, but not at every single budget
  (section 8).
- **The encoder matters far more than the selector.** DINO to DINOv2 is +30 points; the best selector adds ≤ 6 AUBC points. AL gains
  also shrink with weak features.
- **Failed ideas, analysed below:** BALD top-B (redundant batches of hard indoor scenes, −7 AUBC on DINOv2) and ProbCover (the purity
  heuristic gives tiny balls on multi-label images).
- **Follow-ups (section 7.7):** the MaxHerding cold start is what keeps uncertainty top-B above Random (with a random first batch it
  falls below Random); UHerding is robust to it and to the choice of uncertainty; a robust σ helps on DINOv3; DINOv2 + registers makes
  top-B competitive but the background speckle stays.
- **Annotation-cost proxy** (instance outline length): plain uncertainty looks better and MaxHerding worse than per image, because coverage
  picks cluttered scenes. UHerding stays on top in the mid regime.
- **Best single configuration in a post-hoc ablation:** UHerding on DINOv3 with CLS image vectors, AUBC 61.3 (+7.3 over Random). It wins
  because σ* does not collapse with CLS vectors, so the main grid keeps the a-priori choice (section 7.6).

All numbers are means over 3 seeds × 6 rounds per (encoder, method); the selection never sees val; the head recipe and every selector
hyperparameter were fixed from the pool alone.

## 1. Problem, oracle and budget protocol

**Pool-based active learning.** The pool is the official VOC 2012 `train` segmentation split
(N = 1464 images, `ImageSets/Segmentation/train.txt`); the test set is `val` (1449 images), used only to
report numbers. At round t we have a labelled set L_t (images with masks), the unlabelled pool U_t = pool \ L_t,
and a budget B_t. A selection rule picks a query batch S_t ⊆ U_t, |S_t| = B_t, the oracle returns the masks of S_t,
and L_{t+1} = L_t ∪ S_t. The goal is to choose S_t so that the task model **retrained from scratch** on L_{t+1}
has the highest mIoU on the target distribution (estimated on val):

  max_{S ⊆ U, |S| = B}  E_{(x,y) ~ P} [ mIoU( f_{L ∪ S}(x), y ) ].

The value of a batch depends on L: an image that covers an empty region of feature space is worth a lot
when L is small and nothing once a near-duplicate is already labelled, so selection is re-run every round.

**Oracle** (`src/alseg/oracle.py`). The `Oracle` object owns the pool masks. `query(indices)` returns masks
only for explicitly requested indices, logs every query (round, index, image id, time) and raises
`OracleError` for a repeated index, an already-labelled index, or an index outside the pool.
Selection code (`src/alseg/selectors.py`) receives image vectors, the indices of L and the outputs of the
model trained on L; it never receives the oracle or a pool mask. The test
`tests/test_oracle_and_loop.py::test_selection_never_reads_unlabeled_masks` runs whole AL loops twice,
the second time with every never-queried mask replaced by random labels, and checks that every selected
batch is identical.

**Void.** Label 255 is ignored in the loss (`ignore_index=255`) and in every metric.

**Budget schedule** (cumulative labelled images): 21 → 42 → 84 → 168 → 336 → 672, i.e. batches of
21, 21, 42, 84, 168, 336, plus the full train split (1464) as the upper bound. Note that 672 is 46% of the pool,
so at the high end all methods share most of their images.

**Cold start.** L_0 = ∅. Random draws 21 images; MaxHerding, TypiClust and ProbCover are label-free and run
as usual. Methods that need a trained model (both uncertainty top-B variants, both UHerding variants, BADGE)
use the **MaxHerding batch** as the round-0 fallback. Justification: UHerding with a constant uncertainty is
MaxHerding (the first limiting case), so with no model the only consistent choice for UHerding is MaxHerding,
and giving every model-based method the same fallback keeps their round-1 sets identical, so later differences
come from the selection rule.

**Iterative protocol** (`src/alseg/loop.py::run_al`): select with the model of the previous round → query the
oracle → train a new head from scratch on L → evaluate on val → compute what the next selection needs from L only.
Seeds 0, 1, 2 repeat the whole protocol (head initialisation, minibatch order, Random draws, K-fold splits);
the starting conditions inside a seed are identical for all methods.

**Annotation cost.** The primary unit is one fully annotated image. After the runs, the oracle's
`SegmentationObject` masks give two segmentation-specific proxies per image (`scripts/pool_stats.py`,
analysis only): the number of object instances and the instance outline length in pixels (object pixels with
a 4-neighbour of another instance id or void; VOC draws a void band around objects, so class-to-class edges
rarely touch and the instance outline is what an annotator traces). Pool statistics: 2.4 instances
per image on average (median 2, max 38), outline 1662 px on average (median 1333).

## 2. Task model (identical for every method)

`src/alseg/head.py`. Each image is resized to 448×448 and passed once through the frozen encoder; the
patch tokens after the final norm are cached in fp16 (`scripts/extract.py`). The head is a linear layer on
standardised tokens (a 1×1 convolution), its logits are upsampled bilinearly, and it is trained with
cross-entropy ignoring 255. Masks for training are stored at 128×128 (nearest); evaluation upsamples logits to the
original image size. Channel mean and standard deviation for standardisation are computed over all pool tokens
(label-free).

**Recipe, fixed before any AL run and identical for every method and encoder** (`config.yaml: head`):
AdamW, lr 3e-3, weight decay 1e-4, cosine schedule, batch 8 images, steps = max(500, 200 · |L| / 8)
(500 steps at 21–42 images, 16.8k at 672, 36.6k for the full split), weights initialised N(0, 0.01²) with the run seed.

**How it was set without val** (`scripts/recipe.py`, `results/recipe_*`): random pool subsets of 42 and 336 images
were labelled through the oracle only for this purpose. Recipes were compared by 4-fold cross-validation
inside each subset, for DINOv2 and DINOv3:

| Subset | lr 3e-4, 10–50 ep | lr 1e-3, 50 ep | lr 3e-3, 50 ep | lr 3e-3, 100 ep | **lr 3e-3, 200 ep** | lr 1e-2, 100 ep | lr 1e-2, 200 ep |
|---|---|---|---|---|---|---|---|
| 42 images, DINOv2 (500 steps) | 16.7 | 18.9 | **19.2** | 19.2 | 18.6 | 17.4 | 16.7 |
| 336 images, DINOv2 | 38.5–49.6 | 59.7 | 65.7 | 67.6 | **69.8** | 70.2 | 68.9 |
| 336 images, DINOv3 | 40.3–52.1 | 61.5 | 64.1 | 68.2 | **69.8** | 70.0 | 68.9 |

(CV mIoU in %. The absolute numbers are low because a held-out fold of ~10 images misses most classes, and a missed
class that is predicted anywhere gets IoU = 0. Only the ranking is used.) The first grid showed the head
under-trained (CV mIoU still rising at the largest lr and epochs), so it was extended. Raising the number of steps
or lr hurts at 42 images (over-fitting) and helps at 336, so the recipe uses lr 3e-3 with a 500-step floor
and 200 epochs: best at 42 images and within 0.4 points of the best at 336. With this recipe the full-data upper bound is
79.0 (DINOv2) and 80.1 (DINOv3) mIoU, the same range as the linear-probe VOC results reported in the DINOv2 paper (which trains on the 10k-image trainaug set; we have 1464 images).

**Target metric**: mIoU over the 21 classes (background included) on val, from one confusion matrix over all
valid pixels of the split.

**Complementary metrics** (all in every per-round CSV or added post hoc by `scripts/report.py`):

| Metric | Why it matters for active learning |
|---|---|
| AUBC: normalised area under the mIoU-vs-log₂(budget) curve | one number for "better across the whole schedule", not at one lucky budget |
| gain over Random at each budget | Random is the baseline any selection cost must beat |
| worst-5-class IoU | selection that ignores rare classes hurts the tail first; mean IoU hides it |
| mean class accuracy, pixel accuracy | pixel accuracy is dominated by background, the gap between the two shows class imbalance |
| ECE (15 bins) of the task model on val | uncertainty-based selection is only as good as the model's confidence |
| classes present in L, min images per class in L (oracle, post hoc) | coverage of the label space; at 21 images a missing class means IoU = 0 for it |
| instances and outline length in L (oracle, post hoc) | annotation cost per image differs by up to 40×; a method can win per image and lose per click |
| selection wall-clock time | the price of the selector itself |

## 3. Uncertainty for segmentation

`src/alseg/uncertainty.py`. Both proposals use a **K-fold ensemble of linear heads** (K = 5, member k
trained on L without fold k). A linear head with cross-entropy is a convex problem, so heads trained on the
same L from different initialisations converge to almost the same solution and would not disagree; the diversity
has to come from the data, which is what K-fold subsets give (the same idea as bagging). The ensemble costs one
extra training pass: all K heads are trained jointly, each on its own subset.

**Temperature.** τ is chosen on L only: every labelled image is predicted by the member that did not see it
(out-of-fold), and τ ∈ geomspace(0.1, 10, 49) minimising the pixel-level ECE (15 bins) of these held-out
predictions is used to scale the logits of every member before the softmax.

For a pixel with member probabilities p_k and their mean p̄:

- total uncertainty: H[p̄] = −Σ_c p̄_c log p̄_c
- aleatoric part: E_k H[p_k] (each member is unsure: object boundaries, ambiguous texture)
- epistemic part: H[p̄] − E_k H[p_k] = mutual information between the prediction and the head (BALD): members trained on
  different subsets of L disagree, i.e. the pixel looks unlike anything they were trained on.

**Proposal 1, `ent`: calibrated predictive entropy with class-balanced aggregation.** Pixel score H[p̄]; image score =
the mean over predicted classes c of the mean H[p̄] inside the region predicted as c. Captures total uncertainty.
Aggregation matters on VOC: background is about 70% of the pixels, so a plain mean ranks images by how confident
the background is; class-balanced averaging gives a small uncertain object the same weight as the background around it.

**Proposal 2, `bald`: epistemic mutual information with top-q aggregation.** Pixel score MI; image score = the mean of the
top 5% of pixels. MI is near zero on boundaries (all members are unsure in the same way) and high where members
disagree, i.e. where more labels actually help; top-q makes "one unfamiliar object" enough to rank an image high.

**What can go wrong on VOC.** (i) Background dominance under a plain mean. (ii) Every object boundary is uncertain,
and the ground truth itself has a void band there, so boundary-heavy images (many small objects) score high
on aleatoric uncertainty that more labels cannot remove, and they are also the most expensive to annotate.
(iii) Small objects vanish under averaging. (iv) Odd images (drawings, extreme crops, near-empty frames) are uncertain
and uninformative. (v) Top-B picks many near-identical uncertain images, so the batch is redundant.

**Uncertainty maps** (`scripts/viz_uncertainty.py`; L = the 84 images the entropy top-B run had after round 2, seed 0; rows 1–4 are
the most uncertain pool images by the `ent` score, rows 5–8 the least uncertain; the epistemic column uses a 4× smaller colour range):

![uncertainty maps DINOv2](results/figures/uncertainty_maps_dinov2_s14.png)
![uncertainty maps DINOv3](results/figures/uncertainty_maps_dinov3_s16.png)

| | DINOv2 | DINOv3 |
|---|---|---|
| τ* (out-of-fold ECE: τ = 1 → τ*) | 0.75 (5.4% → 2.7%) | 0.68 (7.0% → 2.1%) |
| epistemic share of total entropy, pool mean | 20% | 25% |
| aleatoric, within 2 px of the void band vs elsewhere (nats) | 0.87 vs 0.69 | 0.63 vs 0.55 |
| epistemic, within 2 px of the void band vs elsewhere | 0.21 vs 0.18 | 0.18 vs 0.18 |

What the maps show:

- **Least uncertain images** have one large, well-represented object (four cats, a street with nothing in it). Their uncertainty is a thin
  line along the object outline. That line is mostly **aleatoric**: every member is unsure there and more labels cannot fix it, because
  the ground truth has a void band in the same place.
- **The aleatoric part follows boundaries.** It is 25% (DINOv2) and 15% (DINOv3) higher next to the void band than elsewhere, while the
  epistemic part is flat. Boundary uncertainty is irreducible, so a score that sums it rewards cluttered images that are expensive and
  unhelpful.
- **Most uncertain on DINOv2:** two bulldogs in a bathtub, aircraft against the sky, a locomotive. The uncertain region is not the
  object but the large textureless background (sky, tub, gravel). There the linear head predicts a speckle of spurious classes, and the
  members are all unsure (mostly aleatoric). Class-balanced aggregation gives each spurious class region the same weight as the real object,
  so these images rise to the top. That is why entropy top-B picked sunsets, sea and sky. DINOv2 ViT-S/14 has no register tokens,
  so high-norm artefact tokens in low-information regions were a candidate cause; the registers run in section 7.7 shows they are at
  most part of it (the speckle stays with registers).
- **Most uncertain on DINOv3** (4 register tokens): a wing seen from the cabin (a genuinely unusual view), cows in long grass that the head
  labels as another animal, and a cluttered fair booth. The epistemic map is high on the misclassified animals: different K-fold members
  name them differently. These are images where a label actually helps, which matches entropy top-B doing better on DINOv3 than on DINOv2
  (ΔAUBC +2.8 vs +1.8).
- **Epistemic vs aleatoric.** Epistemic uncertainty (mutual information) is where members trained on different subsets of L disagree: unseen
  appearance, confusable classes, and the textureless backgrounds where a linear head has no evidence. Aleatoric uncertainty (expected
  entropy) is ambiguity every member shares: boundaries, tiny objects, mixed patches at 14–16 px resolution. On VOC the epistemic part is only
  20–25% of the total, so a total-entropy score is mostly an aleatoric score. Yet ranking by the epistemic part alone (BALD) did worse
  (section 7.5), because its top images are near-identical hard indoor scenes. A useful uncertainty score has to be combined with
  diversity, which is what UHerding does.

## 4. MaxHerding and UHerding

`src/alseg/herding.py`, implemented in PyTorch following the lecture: rows of the kernel matrix are targets
(every pool image), columns are candidates (unlabelled images), the greedy step maximises the marginal gain,
and coverage is updated by a maximum.

- Image vector h(x): mean of the patch tokens after the final norm, L2-normalised. A VOC image often has several
  objects (1.5 foreground classes and 2.4 instances on average); the CLS token is trained to summarise the dominant
  object, while the mean of patch tokens keeps every region, which is what a segmentation model has to learn from.
  GeM and CLS are implemented as alternatives (`image_vectors`).
- Kernel: k(x, s) = exp(−‖h(x) − h(s)‖² / σ²).
- Generalised coverage of the pool by A: C(A) = (1/N) Σ_i w_i max_{s∈A} k(x_i, s). MaxHerding: w_i = 1.
  UHerding: w_i = U(x_i), the uncertainty of the **target** from the current model (labelled targets get w = 0;
  they are covered anyway because k(x, x) = 1).
- Greedy step: m_i = max_{s ∈ L ∪ S} k(x_i, s); gain(c) = Σ_i w_i max(k(x_i, c) − m_i, 0); pick c* = argmax over
  unlabelled c; update m ← max(m, k(·, c*)). The maximum (not a sum) is what makes a second candidate next to an
  already-chosen one worthless: the targets it would cover are already covered.
- The weights belong to the targets, not to the candidates: a candidate is valuable if it covers many uncertain
  points around it, not if it is uncertain itself (that is top-B, the σ → 0 limit).
- Scale: the full N×N kernel is precomputed when N ≤ 16384 (1464² here); otherwise kernel columns are computed in
  chunks on the fly, so memory is O(N · chunk).
- **σ for MaxHerding**: median heuristic, the median pairwise distance between pool vectors (label-free; it puts
  the kernel's length scale at the typical distance in the data). The MaxHerding paper itself uses a fixed length
  scale of 1 for normalised features and reports low sensitivity to it.
- **σ for UHerding** (original heuristic): σ* = min_{u ≠ v ∈ L} ‖h(u) − h(v)‖, recomputed every round.
  As L grows, σ* shrinks and UHerding moves from coverage towards uncertainty.
- **τ for UHerding**: ECE-optimal temperature on held-out parts of L (section 3).
- The two UHerding variants use the two uncertainty proposals as weights: `uherding_ent` and `uherding_bald`.

**Sanity checks** (`tests/test_herding.py`, `tests/test_oracle_and_loop.py`, all pass with `uv run pytest`):

- constant weights (1 and 0.5): UHerding selects exactly the MaxHerding batch, with and without a labelled set;
- σ = 1e-4 with distinct features: UHerding selects exactly the top-B uncertainty batch;
- no duplicate or already-labelled index is ever selected, for all nine methods and several budgets; the loop also
  asserts it every round, and the oracle refuses repeats;
- selection code never reads oracle labels of U (the poisoned-mask test above);
- the model-based cold-start fallback equals the MaxHerding batch;
- Appendix 2, exercises 3 and 4, by hand and in code: MaxHerding on {0, 1, 2, 6, 7, 9} with σ = 2 picks 1 then 7
  (top-2 by first-step gain would pick the redundant pair 1, 2); UHerding with L = {1} and the given weights picks
  7 then 2, while MaxHerding picks 7 then 9.

**σ and τ trajectories** (UHerding, mean over seeds; `results/figures/sigma_tau.png`). Each value is the one used to
select the batch that brought L to the listed size. Round 0 is the MaxHerding fallback with the median σ.

![sigma and tau](results/figures/sigma_tau.png)

| \|L\| after the batch | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| DINOv2: σ (MaxHerding median = 1.31) | 1.31 | 0.78 | 0.75 | 0.58 | 0.57 | 0.55 |
| DINOv2: τ* | – | 0.70 | 0.80 | 0.68 | 0.70 | 1.18 |
| DINOv3: σ (MaxHerding median = 0.93) | 0.93 | 0.42 | 0.42 | 0.41 | 0.41 | 0.41 |
| DINOv3: τ* | – | 0.91 | 0.85 | 0.75 | 0.78 | 1.10 |

- σ* falls fast and then stalls. It is a minimum over pairs, so it can only shrink, and one close pair decides it.
  With DINOv3 the 21 MaxHerding images already contain a pair at distance 0.417 and σ* stays there for the rest of the run,
  at 45% of the median σ. From round 1 on, DINOv3's UHerding is therefore more uncertainty-driven than DINOv2's (σ*/median 0.59 at 42).
  That is consistent with UHerding trailing MaxHerding at 42 images on DINOv3 (40.4 vs 42.1) but not on DINOv2 (42.6 vs 42.6).
  The failure mode of the heuristic is visible: a single near-duplicate pair in L would set σ* ≈ 0 and turn UHerding into top-B.
- τ* < 1 until |L| = 336 and > 1 at the last selection. Out-of-fold, the linear head is *under*-confident when it is trained on
  few images (small logits after weight decay, smooth bilinear upsampling), so calibration sharpens the softmax. This is the opposite
  of what the UHerding paper reports for deep networks (large τ* at small |L|, making U nearly constant). Temperature scaling
  cuts the out-of-fold pixel ECE from 5–10% to 2–4% at 21–168 labelled images (DINOv2: 10.5% → 3.4% at the first selection;
  columns `ece_oof_tau1`, `ece_oof` of the per-round CSVs).

## 5. Encoders

Three frozen ViT-S encoders of the same size, so model size is not a confounder (`scripts/extract.py`,
`results/encoders/*.json`; one RTX 4090, bf16 autocast, batch 64, 448×448 input, 8 data-loader workers):

| Encoder (timm weights) | Params | Pretraining data | Patch grid at 448 | Extraction, pool + val (2913 images) | Peak GPU memory | Feature cache, fp16 |
|---|---|---|---|---|---|---|
| DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | 21.9 M | LVD-142M (curated web images) | 32×32 | 10.9 s (266 img/s) | 1.16 GB | 2.29 GB |
| DINOv3 ViT-S/16 (`vit_small_patch16_dinov3.lvd1689m`), 4 register tokens | 21.6 M | LVD-1689M (curated Instagram images) | 28×28 | 10.5 s (278 img/s) | 0.95 GB | 1.75 GB |
| DINO ViT-S/16 (`vit_small_patch16_224.dino`) | 21.9 M | ImageNet-1k, no labels | 28×28 | 9.6 s (302 img/s) | 0.95 GB | 1.75 GB |

Extraction speed is bounded by JPEG decoding, not by the encoder. The patch-14 model produces 31% more tokens
at the same input size, which shows up in cache size and in the cost of every head step.

**Why these.** DINOv2 and DINOv3 are the strongest self-supervised dense features available at ViT-S size,
and both papers report linear-probe segmentation, which is exactly our task model. DINO (v1) is the
contamination control: it was pretrained on ImageNet-1k only. I-JEPA was considered and rejected because its
public checkpoints are ViT-H/14 and larger (≥ 630 M parameters), which would make model size the confounder.
DINOv3 is loaded from timm's mirror; the official `facebook/dinov3-*` repositories are gated and the access
request was still pending.

**No VOC-tuned weights.** Only the self-supervised backbones are used. The VOC 2012 linear segmentation heads
released with DINOv2 and every torchvision segmentation model (trained on COCO with VOC classes) are not used anywhere.

**Could the pretraining data contain VOC images?**

- *DINOv2: yes, by design for VOC train.* Table 15 of the DINOv2 paper lists "Pascal VOC 2012 (seg.)" with
  1,464 images as a retrieval seed for LVD-142M: about 1 M web images were selected because they cluster with VOC
  train images. Table 18 marks VOC 2012 as "retrieving pretraining data: yes, as is: no", so the VOC images
  themselves were not added, only look-alikes. The authors also removed near-duplicates of the test and validation
  sets of their evaluation benchmarks (SSCD copy detection), and VOC 2012 is one of those benchmarks, so val
  copies should have been filtered out. Our pool is exactly those 1,464 seed images. DINOv2 was therefore pretrained
  on a distribution tilted towards VOC train, which can make its features unusually good on this pool.
- *DINOv3: unknown.* LVD-1689M mixes hierarchical k-means curation of about 17 B Instagram images, retrieval
  around unnamed "seed datasets", and raw ImageNet-1k/22k and Mapillary. The paper names neither the seed datasets
  nor any deduplication against evaluation sets, so VOC-like and even VOC images cannot be ruled out. VOC photos come from
  Flickr, not Instagram, which makes exact copies less likely.
- *DINO: no VOC by construction.* ImageNet-1k only. It still contains the same object categories, and some
  Flickr photos may appear in both datasets.

The DINO model is the clean reference for the question "does encoder choice matter".

## 6. Baselines

Required: Random, Uncertainty top-B (both proposals), full-data upper bound.
Optional (bonus), adapted to segmentation through the same image vectors or the same linear head:

- **TypiClust** (TPC_RP): k-means with |L| + B clusters (capped at 500); repeatedly take the cluster with the fewest
  labelled points (ties: the largest; clusters with < 5 points skipped) and add its most typical point,
  typicality = 1 / mean distance to the 20 nearest neighbours inside the cluster.
- **ProbCover**: δ is the largest radius whose balls are ≥ 95% pure with respect to k-means pseudo-labels
  (k = 21, label-free); then greedy max coverage on the δ-ball graph.
- **BADGE**: the gradient of the cross-entropy w.r.t. the head weights with the predicted ("hallucinated") label is
  (p − onehot(ŷ)) ⊗ feature for every patch; the image embedding is its mean over patches (21 × 384 = 8064 dims);
  k-means++ seeding on these embeddings picks the batch. Uses the MaxHerding cold-start fallback.

## 7. Results

Grid: 3 encoders × 9 methods × 6 rounds × 3 seeds = 486 AL rounds, plus 9 full-data runs (`results/runs/`).
Numbers are val mIoU in %, mean ± std over seeds 0–2. MaxHerding, TypiClust and ProbCover select deterministically
from the features, so their std comes only from head initialisation. Random also varies in which images are drawn,
which is why its std is large at small budgets.

### 7.1 Learning curves

![learning curves, required methods](results/figures/learning_curves_required.png)
![learning curves, all methods](results/figures/learning_curves_all.png)
![gain over random](results/figures/gain_over_random.png)

### 7.2 Summary table: mIoU at each budget, AUBC, gain over Random

AUBC is the mean mIoU over the budget range with log₂ spacing, i.e. the area under the curves above divided by the width
of the x-axis. ΔAUBC is the difference to Random in mIoU points.

**DINOv2 ViT-S/14** (full-data upper bound: 79.0 ± 0.0 mIoU)

| Method | 21 | 42 | 84 | 168 | 336 | 672 | AUBC | ΔAUBC vs Random |
|---|---|---|---|---|---|---|---|---|
| Random | 22.5 ± 3.4 | 33.6 ± 2.9 | 49.9 ± 2.7 | 66.3 ± 2.4 | 76.0 ± 0.5 | 77.6 ± 0.5 | 55.2 ± 1.5 | +0.00 |
| Uncertainty top-B (entropy) | 27.3 ± 0.1 | 35.6 ± 1.1 | 51.9 ± 3.6 | 68.7 ± 1.3 | 75.6 ± 0.8 | 78.6 ± 0.2 | 57.0 ± 0.4 | +1.78 |
| Uncertainty top-B (BALD) | 27.3 ± 0.1 | 29.2 ± 0.7 | 35.4 ± 0.9 | 50.2 ± 3.0 | 73.2 ± 2.0 | 77.8 ± 0.3 | 48.1 ± 1.1 | -7.08 |
| MaxHerding | 27.3 ± 0.1 | 42.6 ± 0.2 | 55.4 ± 0.1 | 70.2 ± 0.0 | 76.3 ± 0.0 | 77.2 ± 0.0 | 59.4 ± 0.1 | +4.19 |
| UHerding (entropy) | 27.3 ± 0.1 | 42.6 ± 0.3 | 60.1 ± 0.7 | 72.6 ± 0.5 | 75.9 ± 0.8 | 78.5 ± 0.3 | 60.8 ± 0.1 | +5.65 |
| UHerding (BALD) | 27.3 ± 0.1 | 37.8 ± 1.6 | 51.7 ± 0.7 | 69.5 ± 0.7 | 75.5 ± 0.5 | 78.1 ± 0.2 | 57.5 ± 0.2 | +2.28 |
| TypiClust | 28.4 ± 1.3 | 41.3 ± 1.7 | 53.9 ± 1.9 | 68.7 ± 0.7 | 74.9 ± 0.1 | 76.6 ± 0.3 | 58.3 ± 0.7 | +3.08 |
| ProbCover | 16.6 ± 0.1 | 29.2 ± 0.3 | 37.8 ± 0.3 | 61.7 ± 0.1 | 74.9 ± 0.0 | 77.2 ± 0.0 | 50.1 ± 0.1 | -5.07 |
| BADGE | 27.3 ± 0.1 | 38.0 ± 1.9 | 53.3 ± 1.1 | 70.0 ± 0.4 | 76.2 ± 0.7 | 78.1 ± 0.3 | 58.0 ± 0.5 | +2.87 |

**DINOv3 ViT-S/16** (full-data upper bound: 80.1 ± 0.1 mIoU)

| Method | 21 | 42 | 84 | 168 | 336 | 672 | AUBC | ΔAUBC vs Random |
|---|---|---|---|---|---|---|---|---|
| Random | 22.8 ± 4.6 | 32.2 ± 3.6 | 47.3 ± 2.3 | 63.5 ± 2.5 | 76.5 ± 0.2 | 78.5 ± 1.4 | 54.0 ± 1.5 | +0.00 |
| Uncertainty top-B (entropy) | 28.8 ± 0.1 | 35.1 ± 1.2 | 52.5 ± 1.2 | 66.2 ± 0.6 | 76.4 ± 0.4 | 79.2 ± 0.2 | 56.8 ± 0.5 | +2.78 |
| Uncertainty top-B (BALD) | 28.8 ± 0.1 | 32.2 ± 1.4 | 43.2 ± 1.6 | 58.9 ± 4.9 | 74.8 ± 2.0 | 78.7 ± 0.1 | 52.6 ± 1.7 | -1.47 |
| MaxHerding | 28.8 ± 0.1 | 42.1 ± 0.1 | 50.8 ± 0.2 | 66.7 ± 0.1 | 77.3 ± 0.1 | 77.1 ± 0.0 | 58.0 ± 0.1 | +3.93 |
| UHerding (entropy) | 28.8 ± 0.1 | 40.4 ± 1.6 | 54.3 ± 1.6 | 68.7 ± 0.9 | 76.7 ± 0.5 | 78.6 ± 0.2 | 58.8 ± 0.5 | +4.73 |
| UHerding (BALD) | 28.8 ± 0.1 | 37.5 ± 1.0 | 47.5 ± 0.5 | 64.3 ± 1.9 | 75.0 ± 0.1 | 78.4 ± 0.3 | 55.6 ± 0.2 | +1.52 |
| TypiClust | 30.3 ± 1.6 | 39.0 ± 0.6 | 49.3 ± 3.4 | 63.2 ± 0.1 | 75.0 ± 0.4 | 77.7 ± 0.1 | 56.1 ± 0.6 | +2.06 |
| ProbCover | 20.5 ± 0.1 | 32.3 ± 0.2 | 37.0 ± 0.1 | 56.4 ± 0.1 | 73.9 ± 0.1 | 77.6 ± 0.0 | 49.8 ± 0.0 | -4.29 |
| BADGE | 28.8 ± 0.1 | 39.3 ± 1.0 | 54.9 ± 0.4 | 70.8 ± 2.1 | 77.0 ± 1.2 | 79.0 ± 0.1 | 59.2 ± 0.6 | +5.13 |

**DINO ViT-S/16** (full-data upper bound: 48.4 ± 0.0 mIoU)

| Method | 21 | 42 | 84 | 168 | 336 | 672 | AUBC | ΔAUBC vs Random |
|---|---|---|---|---|---|---|---|---|
| Random | 9.3 ± 2.0 | 14.2 ± 1.2 | 23.4 ± 2.2 | 33.1 ± 1.2 | 39.9 ± 0.8 | 44.6 ± 0.3 | 27.5 ± 1.1 | +0.00 |
| Uncertainty top-B (entropy) | 10.8 ± 0.1 | 14.3 ± 0.3 | 23.4 ± 0.9 | 30.9 ± 0.4 | 37.9 ± 0.9 | 44.9 ± 0.3 | 26.9 ± 0.1 | -0.63 |
| Uncertainty top-B (BALD) | 10.8 ± 0.1 | 13.1 ± 0.6 | 19.5 ± 2.4 | 28.6 ± 2.1 | 38.7 ± 0.4 | 45.3 ± 0.2 | 25.6 ± 0.8 | -1.91 |
| MaxHerding | 10.8 ± 0.1 | 15.6 ± 0.1 | 26.2 ± 0.1 | 35.1 ± 0.1 | 39.4 ± 0.0 | 42.9 ± 0.1 | 28.6 ± 0.0 | +1.11 |
| UHerding (entropy) | 10.8 ± 0.1 | 14.2 ± 0.0 | 25.8 ± 0.1 | 34.0 ± 0.4 | 40.2 ± 0.5 | 45.0 ± 0.1 | 28.4 ± 0.2 | +0.91 |
| UHerding (BALD) | 10.8 ± 0.1 | 14.2 ± 0.4 | 22.7 ± 2.1 | 33.4 ± 1.3 | 39.9 ± 0.3 | 45.5 ± 0.3 | 27.7 ± 0.3 | +0.15 |
| TypiClust | 10.9 ± 0.6 | 15.6 ± 0.7 | 24.3 ± 0.7 | 33.0 ± 1.9 | 38.2 ± 2.3 | 41.9 ± 1.3 | 27.5 ± 0.8 | +0.00 |
| ProbCover | 9.6 ± 0.0 | 12.9 ± 0.1 | 24.2 ± 0.1 | 33.6 ± 0.1 | 40.3 ± 0.0 | 44.6 ± 0.0 | 27.6 ± 0.0 | +0.13 |
| BADGE | 10.8 ± 0.1 | 15.6 ± 0.4 | 24.3 ± 0.4 | 34.1 ± 0.6 | 40.4 ± 1.2 | 44.9 ± 0.4 | 28.5 ± 0.3 | +0.96 |

Gain over Random at each budget, in mIoU points:

**DINO ViT-S/16**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +1.5 | +0.1 | +0.0 | -2.2 | -2.0 | +0.3 |
| Uncertainty top-B (BALD) | +1.5 | -1.0 | -3.9 | -4.5 | -1.2 | +0.6 |
| MaxHerding | +1.5 | +1.4 | +2.8 | +2.0 | -0.5 | -1.7 |
| UHerding (entropy) | +1.5 | +0.1 | +2.4 | +0.8 | +0.3 | +0.4 |
| UHerding (BALD) | +1.5 | -0.0 | -0.7 | +0.3 | +0.0 | +0.8 |
| TypiClust | +1.6 | +1.5 | +0.9 | -0.1 | -1.7 | -2.7 |
| ProbCover | +0.3 | -1.2 | +0.8 | +0.4 | +0.5 | -0.0 |
| BADGE | +1.5 | +1.4 | +0.9 | +1.0 | +0.5 | +0.3 |

**DINOv2 ViT-S/14**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +4.9 | +2.0 | +2.0 | +2.4 | -0.4 | +1.0 |
| Uncertainty top-B (BALD) | +4.9 | -4.4 | -14.5 | -16.1 | -2.9 | +0.2 |
| MaxHerding | +4.9 | +9.0 | +5.5 | +4.0 | +0.3 | -0.4 |
| UHerding (entropy) | +4.9 | +8.9 | +10.2 | +6.4 | -0.1 | +0.8 |
| UHerding (BALD) | +4.9 | +4.2 | +1.8 | +3.3 | -0.5 | +0.5 |
| TypiClust | +6.0 | +7.7 | +4.0 | +2.4 | -1.2 | -1.0 |
| ProbCover | -5.8 | -4.4 | -12.1 | -4.6 | -1.1 | -0.4 |
| BADGE | +4.9 | +4.4 | +3.4 | +3.8 | +0.1 | +0.4 |

**DINOv3 ViT-S/16**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +6.0 | +2.9 | +5.2 | +2.7 | -0.1 | +0.7 |
| Uncertainty top-B (BALD) | +6.0 | +0.0 | -4.1 | -4.6 | -1.7 | +0.2 |
| MaxHerding | +6.0 | +9.9 | +3.5 | +3.1 | +0.8 | -1.3 |
| UHerding (entropy) | +6.0 | +8.2 | +7.0 | +5.1 | +0.2 | +0.2 |
| UHerding (BALD) | +6.0 | +5.3 | +0.2 | +0.7 | -1.5 | -0.1 |
| TypiClust | +7.5 | +6.7 | +2.0 | -0.3 | -1.5 | -0.7 |
| ProbCover | -2.3 | +0.1 | -10.3 | -7.1 | -2.6 | -0.9 |
| BADGE | +6.0 | +7.1 | +7.6 | +7.3 | +0.5 | +0.5 |

Images Random needs to reach the same mIoU (log-linear interpolation of the Random curve). Above 336 the Random curve
is almost flat, so these numbers are unreliable there:

**DINOv2 ViT-S/14**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 28 | 46 | 91 | 200 | 326 | > 672 |
| Uncertainty top-B (BALD) | 28 | 32 | 45 | 85 | 274 | > 672 |
| MaxHerding | 28 | 61 | 106 | 223 | 378 | 561 |
| UHerding (entropy) | 28 | 61 | 129 | 264 | 333 | > 672 |
| UHerding (BALD) | 28 | 50 | 91 | 212 | 324 | > 672 |
| TypiClust | 30 | 58 | 100 | 199 | 309 | 431 |
| ProbCover | < 21 | 32 | 50 | 138 | 310 | 566 |
| BADGE | 28 | 51 | 97 | 219 | 359 | > 672 |

**DINOv3 ViT-S/16**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 33 | 48 | 105 | 194 | 334 | > 672 |
| Uncertainty top-B (BALD) | 33 | 42 | 70 | 138 | 306 | > 672 |
| MaxHerding | 33 | 66 | 98 | 198 | 442 | 419 |
| UHerding (entropy) | 33 | 61 | 113 | 221 | 361 | > 672 |
| UHerding (BALD) | 33 | 54 | 85 | 174 | 310 | 654 |
| TypiClust | 36 | 57 | 92 | 166 | 309 | 516 |
| ProbCover | < 21 | 42 | 52 | 124 | 292 | 498 |
| BADGE | 33 | 58 | 116 | 248 | 401 | > 672 |

**DINO ViT-S/16**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 26 | 42 | 84 | 144 | 274 | > 672 |
| Uncertainty top-B (BALD) | 26 | 36 | 63 | 122 | 298 | > 672 |
| MaxHerding | 26 | 47 | 102 | 206 | 320 | 526 |
| UHerding (entropy) | 26 | 42 | 100 | 183 | 352 | > 672 |
| UHerding (BALD) | 26 | 42 | 79 | 173 | 337 | > 672 |
| TypiClust | 26 | 47 | 90 | 167 | 282 | 450 |
| ProbCover | 22 | 35 | 89 | 176 | 360 | 671 |
| BADGE | 26 | 47 | 90 | 187 | 362 | > 672 |

### 7.3 Complementary metrics

**DINO ViT-S/16, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 0.2 | 24.4 | 4.2 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.1 |
| Uncertainty top-B (BALD) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| MaxHerding | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| UHerding (entropy) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| UHerding (BALD) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| TypiClust | 0.1 | 27.6 | 6.2 | 16.0 | 0.0 | 67.0 | 36.5 | 0.1 |
| ProbCover | 0.0 | 28.1 | 3.9 | 15.0 | 0.0 | 95.0 | 45.5 | 0.2 |
| BADGE | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |

**DINO ViT-S/16, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 6.6 | 38.8 | 3.9 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 6.5 | 38.0 | 4.1 | 19.3 | 0.3 | 192.7 | 119.5 | 0.0 |
| Uncertainty top-B (BALD) | 3.9 | 35.8 | 3.9 | 19.3 | 0.3 | 185.0 | 127.8 | 0.0 |
| MaxHerding | 7.2 | 41.8 | 4.5 | 20.0 | 2.0 | 215.0 | 135.8 | 0.1 |
| UHerding (entropy) | 7.1 | 41.0 | 3.8 | 20.0 | 2.0 | 211.0 | 130.1 | 0.1 |
| UHerding (BALD) | 3.9 | 39.8 | 3.1 | 20.0 | 1.0 | 217.3 | 145.8 | 0.1 |
| TypiClust | 5.5 | 40.0 | 3.8 | 20.0 | 1.7 | 216.7 | 135.9 | 0.2 |
| ProbCover | 7.2 | 42.2 | 2.7 | 20.0 | 1.0 | 266.0 | 151.9 | 0.0 |
| BADGE | 6.2 | 39.1 | 3.8 | 19.7 | 1.0 | 198.0 | 128.7 | 0.1 |

**DINO ViT-S/16, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 24.4 | 57.0 | 3.4 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 23.2 | 58.2 | 3.0 | 20.0 | 27.0 | 1498.0 | 1144.9 | 0.0 |
| Uncertainty top-B (BALD) | 24.3 | 58.3 | 2.5 | 20.0 | 19.3 | 1484.7 | 1188.3 | 0.0 |
| MaxHerding | 21.3 | 55.4 | 4.0 | 20.0 | 11.0 | 1371.0 | 1013.0 | 0.4 |
| UHerding (entropy) | 23.2 | 57.9 | 3.2 | 20.0 | 19.0 | 1408.7 | 1107.8 | 0.8 |
| UHerding (BALD) | 25.0 | 58.7 | 2.5 | 20.0 | 20.3 | 1475.0 | 1157.6 | 0.6 |
| TypiClust | 22.7 | 53.8 | 3.7 | 20.0 | 11.7 | 1826.0 | 1173.5 | 1.2 |
| ProbCover | 24.0 | 56.7 | 3.6 | 20.0 | 22.0 | 1627.0 | 1050.6 | 0.3 |
| BADGE | 24.7 | 57.2 | 3.0 | 20.0 | 23.3 | 1609.3 | 1140.2 | 0.2 |

**DINOv2 ViT-S/14, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 1.8 | 58.9 | 9.6 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| Uncertainty top-B (BALD) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.2 |
| MaxHerding | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| UHerding (entropy) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| UHerding (BALD) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.3 |
| TypiClust | 3.5 | 65.6 | 9.2 | 17.0 | 0.0 | 43.3 | 33.4 | 0.2 |
| ProbCover | 0.0 | 50.6 | 4.6 | 14.0 | 0.0 | 59.0 | 29.1 | 0.3 |
| BADGE | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |

**DINOv2 ViT-S/14, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 24.9 | 79.5 | 5.6 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 24.4 | 79.2 | 6.8 | 19.3 | 0.7 | 162.0 | 107.8 | 0.0 |
| Uncertainty top-B (BALD) | 11.3 | 75.0 | 2.5 | 19.3 | 0.3 | 176.0 | 136.1 | 0.0 |
| MaxHerding | 28.3 | 85.4 | 5.3 | 20.0 | 3.0 | 243.0 | 146.4 | 0.2 |
| UHerding (entropy) | 33.5 | 83.8 | 6.5 | 20.0 | 3.0 | 217.3 | 134.3 | 0.5 |
| UHerding (BALD) | 26.2 | 84.4 | 4.6 | 20.0 | 2.7 | 216.3 | 145.8 | 0.4 |
| TypiClust | 29.2 | 84.5 | 6.0 | 20.0 | 2.7 | 213.7 | 149.5 | 0.4 |
| ProbCover | 12.9 | 79.4 | 2.7 | 19.0 | 0.0 | 208.0 | 142.9 | 0.1 |
| BADGE | 27.5 | 80.4 | 6.2 | 20.0 | 1.0 | 183.7 | 120.8 | 0.2 |

**DINOv2 ViT-S/14, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 53.6 | 84.7 | 1.7 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 56.1 | 86.0 | 1.7 | 20.0 | 27.3 | 1609.7 | 1124.6 | 0.0 |
| Uncertainty top-B (BALD) | 54.5 | 85.0 | 1.6 | 20.0 | 15.3 | 1581.7 | 1133.2 | 0.0 |
| MaxHerding | 53.2 | 84.4 | 1.9 | 20.0 | 19.0 | 1612.0 | 1091.0 | 1.2 |
| UHerding (entropy) | 55.0 | 85.4 | 1.6 | 20.0 | 24.7 | 1636.0 | 1129.6 | 1.3 |
| UHerding (BALD) | 54.6 | 85.0 | 1.6 | 20.0 | 20.0 | 1651.3 | 1185.5 | 1.1 |
| TypiClust | 51.7 | 84.3 | 1.7 | 20.0 | 26.7 | 1752.3 | 1179.2 | 2.1 |
| ProbCover | 54.3 | 83.9 | 1.9 | 20.0 | 23.0 | 1581.0 | 1057.4 | 1.0 |
| BADGE | 55.2 | 85.1 | 1.6 | 20.0 | 25.0 | 1593.3 | 1145.2 | 0.4 |

**DINOv3 ViT-S/16, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 1.7 | 58.9 | 8.3 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| Uncertainty top-B (BALD) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| MaxHerding | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.3 |
| UHerding (entropy) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| UHerding (BALD) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.2 |
| TypiClust | 5.7 | 69.6 | 7.9 | 18.7 | 0.0 | 87.7 | 48.2 | 0.2 |
| ProbCover | 0.0 | 54.5 | 4.3 | 14.0 | 0.0 | 55.0 | 39.7 | 0.3 |
| BADGE | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |

**DINOv3 ViT-S/16, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 20.0 | 78.9 | 5.3 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 21.2 | 78.4 | 6.0 | 20.0 | 1.0 | 172.0 | 98.3 | 0.0 |
| Uncertainty top-B (BALD) | 18.0 | 79.4 | 4.2 | 20.0 | 2.0 | 206.3 | 142.2 | 0.0 |
| MaxHerding | 25.9 | 84.1 | 4.9 | 20.0 | 2.0 | 250.0 | 155.2 | 0.4 |
| UHerding (entropy) | 30.7 | 82.7 | 5.6 | 20.0 | 1.0 | 227.0 | 146.4 | 0.4 |
| UHerding (BALD) | 20.8 | 84.2 | 3.3 | 20.0 | 2.0 | 254.7 | 162.3 | 0.3 |
| TypiClust | 24.2 | 83.3 | 4.4 | 20.0 | 2.0 | 268.0 | 172.8 | 0.4 |
| ProbCover | 14.6 | 79.9 | 3.3 | 20.0 | 1.0 | 222.0 | 158.3 | 0.2 |
| BADGE | 28.6 | 81.8 | 6.3 | 20.0 | 1.3 | 196.7 | 123.7 | 0.1 |

**DINOv3 ViT-S/16, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 56.5 | 85.6 | 1.7 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 57.6 | 86.4 | 1.6 | 20.0 | 23.7 | 1647.7 | 1134.6 | 0.0 |
| Uncertainty top-B (BALD) | 56.9 | 86.0 | 1.6 | 20.0 | 21.0 | 1607.7 | 1148.5 | 0.0 |
| MaxHerding | 55.6 | 84.6 | 2.1 | 20.0 | 17.0 | 1510.0 | 1041.7 | 1.2 |
| UHerding (entropy) | 56.7 | 86.2 | 1.7 | 20.0 | 24.3 | 1663.7 | 1153.6 | 2.6 |
| UHerding (BALD) | 56.9 | 85.7 | 1.6 | 20.0 | 20.7 | 1603.3 | 1157.5 | 1.4 |
| TypiClust | 55.1 | 85.3 | 1.5 | 20.0 | 23.7 | 1785.3 | 1236.5 | 2.1 |
| ProbCover | 53.8 | 84.4 | 1.9 | 20.0 | 21.0 | 1496.0 | 1028.6 | 1.2 |
| BADGE | 56.2 | 85.8 | 1.7 | 20.0 | 27.0 | 1545.0 | 1124.8 | 0.5 |

### 7.4 Annotation cost: does the conclusion change?

![mIoU vs outline length](results/figures/cost_outline_cum.png)

Gain over Random when every method is compared at the **same instance-outline length** as Random spent:

**DINOv2 ViT-S/14**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +6.2 | +9.4 | +7.0 | +4.4 | +0.1 | +1.0 |
| Uncertainty top-B (BALD) | +5.1 | -3.1 | -14.6 | -13.7 | -2.4 | +0.1 |
| MaxHerding | +6.2 | +9.1 | +4.1 | +4.0 | +0.4 | n/a |
| UHerding (entropy) | +6.3 | +9.9 | +10.2 | +6.9 | +0.1 | +0.8 |
| UHerding (BALD) | +5.8 | +4.8 | +0.3 | +3.5 | -0.3 | +0.3 |
| TypiClust | n/a | +6.5 | +2.1 | +1.0 | -1.7 | -1.1 |
| ProbCover | -4.2 | -5.5 | -12.9 | -4.3 | -1.1 | n/a |
| BADGE | +6.0 | +7.0 | +6.0 | +5.1 | +0.4 | +0.4 |

**DINOv3 ViT-S/16**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | n/a | +11.0 | +10.4 | +5.6 | +0.4 | +0.7 |
| Uncertainty top-B (BALD) | n/a | +0.5 | -4.9 | -3.8 | -1.2 | +0.1 |
| MaxHerding | n/a | +7.8 | +1.7 | +3.3 | +0.8 | n/a |
| UHerding (entropy) | n/a | +7.7 | +5.4 | +6.7 | +0.5 | +0.1 |
| UHerding (BALD) | n/a | +3.2 | -2.6 | +1.5 | -1.0 | -0.2 |
| TypiClust | n/a | +3.0 | -2.0 | -3.2 | -3.3 | -1.1 |
| ProbCover | n/a | -3.1 | -11.5 | -8.0 | -2.3 | n/a |
| BADGE | n/a | +7.8 | +9.4 | +8.1 | +0.7 | +0.5 |

**DINO ViT-S/16**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | n/a | +3.9 | +1.2 | -1.1 | -1.4 | +0.1 |
| Uncertainty top-B (BALD) | n/a | -0.8 | -3.3 | -3.7 | -1.0 | +0.2 |
| MaxHerding | n/a | +1.0 | +2.6 | +2.7 | +0.3 | n/a |
| UHerding (entropy) | n/a | -0.5 | +2.8 | +1.8 | +0.6 | n/a |
| UHerding (BALD) | n/a | -0.5 | -1.9 | +0.8 | +0.1 | +0.6 |
| TypiClust | n/a | +1.2 | +0.8 | -0.1 | -1.8 | -3.0 |
| ProbCover | n/a | -2.0 | -1.3 | -0.3 | +0.5 | n/a |
| BADGE | n/a | +2.7 | +1.5 | +1.7 | +0.8 | +0.2 |

**Partly.** The proxy changes the ranking among the selectors, but not which one is best in the mid regime.

- Methods differ in the kind of image they pick. Plain uncertainty prefers simple, mostly-background images:
  162 instances in L at |L| = 84 against 197 for Random (DINOv2). MaxHerding and TypiClust prefer cluttered scenes that are
  central in feature space: 243 and 214 instances. A coverage method therefore pays more per image.
- Measured in outline pixels, entropy top-B jumps from +2.0 to +7.0 points over Random at 84 images (DINOv2) and to +10.4 (DINOv3),
  because the same number of images is cheaper for it. MaxHerding's low-budget lead shrinks (DINOv3, 84 images: +3.5 → +1.7).
- UHerding (entropy) stays at the top in the mid regime under both units (DINOv2: +10.2 per image, +10.1 per outline pixel at 84).
- BALD and ProbCover stay negative from 84 images on under both units, so their failure is not a cost artefact.

The per-image unit flatters coverage methods. The outline proxy is crude (it ignores that a cluttered image also has more
ambiguous boundaries to argue about), but it says the same thing as the instance count.

### 7.5 Selection analysis (oracle labels used post hoc)

![class distribution at 84](results/figures/class_distribution_84.png)
![first batches](results/figures/first_batches.png)

- **Coverage methods see every class early.** At |L| = 84, MaxHerding and UHerding (entropy) have every one of the 20
  foreground classes with at least 3 images in every seed (DINOv2), TypiClust 2.7 on average. Random has 1.3 images for the rarest class on average, and entropy top-B
  0.7: one class is missing entirely in some seeds. Worst-5-class IoU follows: 33.5 for UHerding against 24.9 for Random
  and 24.4 for entropy top-B.
- **Uncertainty top-B picks odd images.** Its first model-driven batch (row 5 of the thumbnails) is sunsets, sea, sky, an aircraft
  wing seen from the cabin, bottles on a white background. These are images whose small, rare or ambiguous regions get
  high entropy, which is pitfall (iv) of section 3. The class histogram is skewed: 18% of its images contain an aeroplane
  at |L| = 84 against 6% in the pool (DINOv3). Only 13% (DINOv2) and 20% (DINOv3) of its images contain a person, against 30% in the pool.
- **BALD top-B is the most redundant.** On DINOv2 its 42-image batch at round 2 holds 12 dining tables, 10 chairs and 9 cats, mostly
  indoor scenes. Dining table and chair are the hardest VOC classes, and K-fold members disagree most there, so mutual information
  ranks the same kind of scene at the top again and again. Top-B never asks whether the batch already contains such a scene.
  This is the textbook failure of top-B uncertainty, and the reason UHerding puts the weights on targets: UHerding with the
  same BALD weights recovers most of the loss (DINOv2 AUBC 57.5 against 48.1).
- **UHerding's first model-driven batch** (row 6) is diverse: cats, boats, bicycles, a couple, cows, bottles, cars, a train.
- **ProbCover fails here for a segmentation-specific reason.** The purity heuristic picks δ = 0.675 (DINOv2) and 0.5 (DINOv3).
  At that radius 21 balls cover only 13% and 17% of the pool, and 672 balls still cover only 67–69%. With such small balls the greedy
  max-degree rule keeps choosing dense regions of near-identical images, which explains why it is at or below Random at 21–168 images.
  Purity assumes one label per image. A VOC image has 1.5 foreground classes on average plus background, and k-means pseudo-labels
  on mean-pooled vectors split scene types rather than classes, so "pure" balls must be tiny. MaxHerding's Gaussian kernel has no hard
  radius and degrades gracefully, which is the point of generalised coverage.
- **TypiClust** behaves like MaxHerding at low budgets (best single method at 21 images: 28.4 / 30.3) and falls below Random from 336
  images onwards, the expected fate of a purely typical selection once the typical regions are covered.

### 7.6 Ablations of the label-free design choices

`remote/run_ablations.sh`, `results/runs_ablation/`, seeds 0–2. The choices in the main grid (mean-pooled patch vector, median σ for
MaxHerding) were fixed before any run. These ablations were run afterwards to check them, and they did **not** change the main grid:
picking the winner on val would be leakage.

| Encoder | Method | Variant | AUBC | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 | MaxHerding | mean vector, median σ (main) | **59.4** | 27.3 | 42.6 | 55.4 | 70.2 | 76.3 | 77.2 |
| DINOv2 | MaxHerding | CLS vector | 57.0 | 26.6 | 39.2 | 51.4 | 68.1 | 75.2 | 75.8 |
| DINOv2 | MaxHerding | σ = 1 (MaxHerding paper) | 58.4 | 26.8 | 40.4 | 53.1 | 70.3 | 76.0 | 77.6 |
| DINOv2 | UHerding (entropy) | mean vector (main) | **60.8** | 27.3 | 42.6 | 60.1 | 72.6 | 75.9 | 78.5 |
| DINOv2 | UHerding (entropy) | CLS vector | 60.2 | 26.6 | 40.4 | 60.5 | 71.7 | 76.0 | 78.2 |
| DINOv3 | MaxHerding | mean vector, median σ (main) | 58.0 | 28.8 | 42.1 | 50.8 | 66.7 | 77.3 | 77.1 |
| DINOv3 | MaxHerding | CLS vector | 56.6 | 28.4 | 39.6 | 49.3 | 64.6 | 76.6 | 77.3 |
| DINOv3 | MaxHerding | σ = 1 (MaxHerding paper) | **58.4** | 28.8 | 42.4 | 52.0 | 67.0 | 77.3 | 77.4 |
| DINOv3 | UHerding (entropy) | mean vector (main) | 58.8 | 28.8 | 40.4 | 54.3 | 68.7 | 76.7 | 78.6 |
| DINOv3 | UHerding (entropy) | CLS vector | **61.3** | 28.4 | 44.9 | 58.8 | 71.0 | 77.8 | 79.3 |

- **Mean-pooled patches vs CLS for pure coverage.** Mean-pooled patches are better for MaxHerding on both encoders (+2.4 and +1.4 AUBC),
  as argued in section 4. Covering the space of *whole-scene* content matters more for segmentation than covering the dominant object.
- **σ for MaxHerding barely matters,** as the MaxHerding paper reports: median heuristic vs σ = 1 differ by −1.0 / +0.4 AUBC.
- **UHerding on DINOv3 with CLS vectors is the best configuration of the whole study** (61.3 AUBC, +7.3 over Random). The reason is σ*,
  not CLS itself. With CLS vectors σ* is 77% of the median distance after round 0 (1.08 vs 1.40) instead of 45% with mean vectors
  (0.42 vs 0.93), so UHerding stays coverage-like at 42–84 images: 44.9 and 58.8 instead of 40.4 and 54.3. This confirms the diagnosis
  in section 8: the original "minimum labelled distance" heuristic is fragile, and its value depends on how clumped the
  embedding is near the first batch. A more robust rule, e.g. a low quantile of labelled nearest-neighbour distances instead of the
  minimum, is the obvious next step. It was not tried here.

### 7.7 Follow-up experiments (post hoc; the main grid is unchanged)

`remote/run_extra.sh`, seeds 0–2, `results/runs_ablation/{uncertainty,sigma_nn,coldstart}` and `results/runs/dinov2r_s14`.
Each one tests a claim made above.

**DINOv2** (Random: AUBC 55.2)

| Variant | AUBC | Δ vs Random | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|---|---|
| Uncertainty top-B, entropy, class-balanced (main) | 57.0 | +1.78 | 27.3 | 35.6 | 51.9 | 68.7 | 75.6 | 78.6 |
| Uncertainty top-B, entropy, plain mean | 57.9 | +2.71 | 27.4 | 37.6 | 55.2 | 68.4 | 75.4 | 78.4 |
| Uncertainty top-B, margin (as in the UHerding paper) | 57.3 | +2.13 | 27.4 | 34.8 | 53.4 | 69.2 | 76.2 | 78.5 |
| MaxHerding | 59.4 | +4.19 | 27.3 | 42.6 | 55.4 | 70.2 | 76.3 | 77.2 |
| UHerding, U = entropy (main) | 60.8 | +5.65 | 27.3 | 42.6 | 60.1 | 72.6 | 75.9 | 78.5 |
| UHerding, U = margin | 60.6 | +5.40 | 27.4 | 42.8 | 58.2 | 72.5 | 76.5 | 78.5 |
| UHerding, σ = median nearest-labelled-neighbour distance | 60.7 | +5.52 | 27.4 | 42.8 | 59.8 | 72.5 | 75.6 | 78.3 |
| Uncertainty top-B, cold start = Random | 54.2 | -0.93 | 22.5 | 33.1 | 48.2 | 65.5 | 74.0 | 78.6 |
| UHerding, cold start = Random | 59.8 | +4.66 | 22.5 | 42.5 | 58.7 | 72.0 | 75.6 | 78.3 |

**DINOv3** (Random: AUBC 54.0)

| Variant | AUBC | Δ vs Random | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|---|---|
| Uncertainty top-B, entropy, class-balanced (main) | 56.8 | +2.78 | 28.8 | 35.1 | 52.5 | 66.2 | 76.4 | 79.2 |
| Uncertainty top-B, entropy, plain mean | 56.6 | +2.61 | 28.8 | 30.8 | 54.1 | 68.4 | 76.1 | 79.2 |
| Uncertainty top-B, margin (as in the UHerding paper) | 58.5 | +4.44 | 28.8 | 37.7 | 56.9 | 66.8 | 76.9 | 79.5 |
| MaxHerding | 58.0 | +3.93 | 28.8 | 42.1 | 50.8 | 66.7 | 77.3 | 77.1 |
| UHerding, U = entropy (main) | 58.8 | +4.73 | 28.8 | 40.4 | 54.3 | 68.7 | 76.7 | 78.6 |
| UHerding, U = margin | 58.9 | +4.88 | 28.8 | 40.4 | 54.5 | 69.0 | 76.9 | 78.9 |
| UHerding, σ = median nearest-labelled-neighbour distance | 59.3 | +5.30 | 28.8 | 41.6 | 55.4 | 70.0 | 76.0 | 78.5 |
| Uncertainty top-B, cold start = Random | 53.9 | -0.10 | 22.8 | 33.8 | 47.3 | 62.7 | 75.3 | 78.4 |
| UHerding, cold start = Random | 58.6 | +4.54 | 22.8 | 40.3 | 55.0 | 69.8 | 76.8 | 79.1 |

**DINOv2 + 4 registers** (Random: AUBC 53.6)

| Variant | AUBC | Δ vs Random | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|---|---|
| Uncertainty top-B, entropy, class-balanced | 59.5 | +5.89 | 34.4 | 43.2 | 55.9 | 67.0 | 75.3 | 78.2 |
| MaxHerding | 59.4 | +5.76 | 34.4 | 42.4 | 53.9 | 70.3 | 75.2 | 76.2 |
| UHerding, U = entropy | 60.8 | +7.12 | 34.4 | 43.1 | 56.0 | 71.9 | 76.5 | 78.3 |

DINOv2 + registers, full train split: 79.2 mIoU (DINOv2 without registers: 79.0).

What they show:

- **The cold start explains most of uncertainty top-B's lead over Random.** With Random as the round-0 batch, entropy top-B drops below
  Random on both encoders (−0.9 and −0.1 AUBC). With the MaxHerding batch it was +1.8 and +2.8. UHerding barely notices the change
  (−1.0 and −0.2 AUBC): by 42 images it has caught up, because its first model-driven batch is a coverage batch again.
- **The image-score rule matters for top-B, not for UHerding.**
  - For plain top-B the a-priori choice (class-balanced entropy) is not the best one. The plain mean is better on DINOv2
    (+0.9 AUBC), consistent with the speckle failure in section 3, and the paper's margin is better on DINOv3 (+1.7).
  - Inside UHerding the uncertainty only reweights the coverage, and entropy vs margin differ by ≤ 0.25 AUBC. The UHerding paper
    reports the same ("the choice of uncertainty measure has little impact").
- **A more robust σ helps where σ* collapsed.** The median nearest-labelled-neighbour distance instead of the minimum gives
  +0.6 AUBC on DINOv3 (+1.2 at 42 images, +1.3 at 168) and no change on DINOv2 (−0.1). That supports the diagnosis in section 8.
  The CLS-vector run (61.3) suggests the remaining gap is also about the vector, not only σ.
- **Registers make uncertainty competitive, but do not remove the background speckle.**
  - On DINOv2 + 4 registers, entropy top-B ties MaxHerding (59.5 vs 59.4 AUBC) instead of trailing it by 2.4 as on plain DINOv2,
    and UHerding is again best (+7.1 over Random).
  - Part of this is a better cold-start batch: 34.4 mIoU at 21 images vs 27.3.
  - The most uncertain pool images with registers are still aircraft against the sky and cars on concrete, with the same speckle of
    spurious classes in the background (`results/figures/uncertainty_maps_dinov2r_s14.png`). So the speckle is mainly a property of a
    linear head trained on few labels over textureless regions. Artefact tokens are at most a contributing factor.
  - Full-data mIoU with registers: 79.2 (79.0 without).

![uncertainty maps DINOv2 with registers](results/figures/uncertainty_maps_dinov2r_s14.png)

## 8. Conclusions

**1. Which method is best in the low, mid and high budget regimes? Where is the crossover?**

- *Low budget (21–42 images, 1–2 per class): coverage.* At 21 images the label-free coverage batches (MaxHerding, used by
  every model-based method as the cold start, and TypiClust) beat Random by 5–7.5 points on DINOv2/DINOv3. At 42, MaxHerding
  is best: +9.0 (DINOv2) and +9.9 (DINOv3) points over Random, against +2.0 / +2.9 for entropy top-B.
- *Mid budget (84–168, 4–8 per class): hybrids.* UHerding (entropy) leads on DINOv2 (+10.2 and +6.4 points). On DINOv3, BADGE
  (+7.6, +7.3) and UHerding (+7.0, +5.1) lead. Both combine model information with diversity. Pure coverage fades (+3 to +5.5)
  and pure uncertainty top-B never catches up (+2 to +5).
- *High budget (336–672, 23–46% of the pool): nothing reliably beats Random.* All methods are within about ±1.5 points, comparable
  to the seed spread. At 672, entropy top-B is the best of the required methods on both modern encoders (+1.0, +0.7), and MaxHerding
  drops below Random (−0.4, −1.3) because it keeps sampling typical images whose regions are already covered.
- *Crossover between coverage and uncertainty* (MaxHerding vs entropy top-B): between 336 and 672 labelled images, i.e. between
  about 17 and 34 images per class, on all three encoders. MaxHerding is ahead up to 336 and behind at 672.

**2. Does UHerding match or beat the better of MaxHerding and Uncertainty top-B across all regimes, as the paper claims?**

Over the whole schedule, yes on the two modern encoders. Its AUBC is higher than both: 60.8 vs 59.4 (MaxHerding) and 57.0
(top-B) on DINOv2, 58.8 vs 58.0 and 56.8 on DINOv3. Budget by budget, not everywhere:

- DINOv2: ties MaxHerding at 21 and 42, beats the better of the two by +4.7 (84) and +2.4 (168), within noise at 336 (−0.4) and 672 (−0.1).
- DINOv3: below MaxHerding at 42 (−1.7) and 336 (−0.6), above the better one at 84 (+1.8) and 168 (+2.0), below top-B at 672 (−0.6).
- DINO: below MaxHerding at 42–168 (by 0.4–1.4), above both at 336–672 (+0.8, +0.1); AUBC 28.4 vs 28.6 for MaxHerding.

Why not everywhere:
1. *The σ* heuristic.* On DINOv3 one close pair among the first 21 images fixes σ* at 0.42 for the rest of the run, so UHerding leans
   towards uncertainty already at 42 images, which is exactly where pure coverage is strongest. A robust σ (median nearest-labelled
   distance) recovers +1.2 mIoU at 42 images and +0.6 AUBC (section 7.7).
2. *Temperature.* Our τ* < 1 sharpens the uncertainty at small budgets. In the paper τ* is large there, U is almost constant and
   UHerding behaves like MaxHerding, so ours departs from coverage earlier.
3. *Uncertainty quality.* With weak features (DINO) entropy top-B is below Random (−0.6 AUBC). Weighting coverage by a near-useless
   signal can only add noise.
4. *Resolution.* At 336–672 the differences are under one point, below what three seeds can resolve.

The paper's claim holds in the sense that matters in practice: UHerding is never far from the best method, while each of its two
parents is clearly worst-in-class in one regime.

**3. How much does the encoder choice matter compared with the selection method?**

Much more. The full-data mIoU is 48.4 (DINO), 79.0 (DINOv2) and 80.1 (DINOv3). Random's AUBC is 27.5, 55.2 and 54.0. The best
selection method adds at most 5.7 AUBC points, and at most about 10 points at its best single budget. Random on DINOv2 with 84 images (49.9)
beats every method on DINO with 672 images (≤ 45.5).

Between the two modern encoders the gap is small: 1.1 points at full data, with DINOv2 slightly ahead at low budgets and DINOv3 at
high ones. That gap is smaller than the effect of the selection method.

Active learning also needs good features to work at all. AL gains are +5.7 / +4.7 AUBC on DINOv2 / DINOv3 and at most +1.1 on DINO,
because both the kernel distances of coverage and the confidence of the head come from the same features.

**4. Recommendation: given a budget of N images and the best encoder, what would you deploy, and is active learning worth its cost?**

Pick the encoder first: DINOv3 (highest ceiling) or DINOv2 (slightly better below 100 images). No selector compensates for weak features.

| Budget | Deploy |
|---|---|
| N ≤ ~2 images per class (≤ 42 here) | MaxHerding with the median-heuristic σ: label-free, deterministic, < 1 s |
| ~4–16 images per class (84–336) | MaxHerding for the first batch, then UHerding with calibrated class-balanced entropy (or BADGE) |
| ≳ 20–30 images per class, or more than about a quarter of the pool | random sampling: within noise of every method here, and simpler |

In the mid regime this gives +5 to +10 mIoU over Random. To reach UHerding's mIoU on DINOv2, Random needs 129 images instead of 84
and 264 instead of 168, which saves 45–96 annotated images.

**Is it worth the extra cost? Yes, below about 20 labels per class.** Selection takes under 2 s. The uncertainty ensemble costs one
extra head training per round, 10–40 s on a GPU. Full VOC masks take about 4 minutes of human time per image (Bearman et al., 2016),
so the saved images are worth 3–6 hours of annotation.

If annotators are paid per polygon rather than per image, plain entropy top-B looks better and MaxHerding worse (section 7.4).
UHerding stays the safe default under both units.

## Reproducing

```bash
uv sync
uv run pytest                                   # sanity checks, CPU, ~1 min
uv run python scripts/extract.py                # cache features + masks (GPU: ~10 s per encoder)
uv run python scripts/recipe.py                 # task-model recipe by CV inside the pool (never val)
uv run python scripts/run_al.py --encoders dinov2_s14 --methods uherding_ent --seeds 0   # one (encoder, method) run
uv run python scripts/run_al.py                 # the whole grid from config.yaml
uv run python scripts/viz_uncertainty.py --encoder dinov2_s14
uv run python scripts/pool_stats.py && uv run python scripts/report.py
bash remote/run_ablations.sh                    # CLS-vector and sigma = 1 ablations (results/runs_ablation)
```

On the pod everything above is chained by `remote/run_all.sh` (one process per encoder × seed, 6 in parallel on one RTX 4090:
the whole grid of 486 rounds + 9 upper bounds took about 50 minutes and cost $1.24 including the ablations).
`remote/runpod_ctl.py create|ssh|terminate` and `remote/pod.sh push|run|bg|pull` drive the pod.

Repository: `src/alseg/` (library: `voc.py` data, `oracle.py`, `encoders.py`, `head.py` task model and ensembles,
`uncertainty.py`, `herding.py` MaxHerding/UHerding, `selectors.py` all selection rules, `loop.py` the AL protocol, `metrics.py`),
`scripts/` (entry points), `tests/` (sanity checks), `results/` (CSVs, JSON selection logs, tables, figures, pod logs in `results/logs`),
`DEFENSE.uk.md` (answers to the theory questions and worked solutions of the practical exercises, in Ukrainian).

Every (encoder, method, seed) run writes `results/runs/<encoder>/<method>_s<seed>.csv` (one row per round: mIoU,
complementary metrics, per-class IoU, σ, τ, timings) and a JSON with the selected image ids per round and the full
oracle query log. `remote/` holds the RunPod helpers used to run everything on one RTX 4090.
