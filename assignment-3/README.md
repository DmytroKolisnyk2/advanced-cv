# AI401 Assignment 3: a small VLM from a frozen SigLIP 2 and SmolLM2, taught to find and describe objects

A text-only language model (SmolLM2-360M-Instruct) gets a frozen image encoder (SigLIP 2 B/16 at 512 px) through a
connector that is trained from scratch on Flickr30k captions. The result is compared with a ready model of exactly
the same architecture trained on far more data (nanoVLM-460M-8k), and both are fine-tuned with one recipe on three
tasks over the RefCOCO photos: find an object by a phrase, describe an object in a box, describe the scene.

**Results in one table** (finding: Acc@0.5 in %, 95% interval from a bootstrap over images; every choice was made
on val, each model was evaluated on the test splits once):

| Model | val, 10,834 phrases | testA, 5,657 | testB, 5,095 |
|---|---|---|---|
| Best constant box, no image | 10.0 [9.1, 11.0] | 11.4 [10.0, 12.7] | 10.1 [8.7, 11.5] |
| Ours, three tasks (the recipe fixed in 6.3) | 65.2 [63.6, 66.7] | 71.6 [69.7, 73.3] | 58.9 [56.6, 61.1] |
| Ours, three tasks + GRPO | 69.3 [67.8, 70.8] | 73.9 [72.1, 75.8] | 63.4 [61.1, 65.7] |
| Ours, find only (LoRA lr 1e-3) | 73.5 [72.0, 74.9] | 78.0 [76.3, 79.7] | 67.7 [65.5, 69.9] |
| Ours, find only + GRPO | 74.3 [72.9, 75.7] | 79.5 [77.9, 81.1] | 69.5 [67.3, 71.7] |
| Ready model, three tasks | 81.5 [80.2, 82.9] | 85.4 [83.8, 86.8] | 76.4 [74.3, 78.5] |

- **Alignment (section 4).** Our version trains, next to the connector, a LoRA that acts only at the positions of
  the image tokens. It lowers the Flickr30k caption loss from 2.168 to 2.085 and adds 2 BLEU-4 points for 16% more
  GPU time, and leaves the text behaviour of the LM exactly as it was (text KL 0). A plain LoRA writes better
  captions and turns the LM into a captioner (text KL 1.11). The connector is the same in both versions, so it
  explains none of the gap.
- **Architecture or data (section 5).** On Flickr30k the ready model is far behind (BLEU-4 15.2 against 32.0): it
  writes captions twice as long, and its training set has no Flickr30k captions. After the same fine-tuning it is
  16.3 points ahead in finding. Its training set contains the COCO photos and the two object tasks in another box
  format, so it is an upper reference rather than a like-for-like competitor.
- **Fine-tuning (section 6).** After 326,000 examples our alignment and the baseline alignment end at the same
  65.2%: the choice of Part 2 washes out. The tasks do not help each other in finding: at the same learning rate
  find only reaches 73.5% and three tasks 59.9%. The learning rate chosen on a short probe turned out to sit at the
  edge of stability: the three-task runs survive its loss spikes, the find-only run collapses to the level of the
  constant box, and this is reported as measured.
- **Does it look (section 7).** With another photo the model falls to 8.0%, below the constant box; with permuted
  image tokens to 47.1% (for captions the same permutation cost 0.01 nats). 73.2% of the answers follow a mirrored
  photo with swapped "left" and "right"; with only the photo mirrored, accuracy on those phrases falls from 70.8
  to 2.7.
- **Where the ready model wins (section 9).** Small objects (53.6 against 30.6), tight boxes (Acc@0.75 53.0
  against 27.3), phrases without spatial words, crowded scenes.
- **GRPO (section 10).** An IoU reward adds 4.1 points on val (McNemar p = 4e-35), 2.4 and 4.5 on the test splits;
  the same number of supervised steps adds 0.6. The price: boxes 10% larger and small objects worse.
  From our best find model the same GRPO adds 0.9 points on val and 1.5-1.8 on the test splits.

## 1. Data, splits and protocol

| Part | Data | Train | Val | Test |
|---|---|---|---|---|
| Alignment (sections 4-5) | Flickr30k, Karpathy split, 5 captions per photo | 29,000 photos, 145,000 captions | 1,014 photos | 1,000 photos |
| Find / describe an object (section 6) | RefCOCO, UNC splits, on COCO train2014 photos | 16,994 photos, 42,404 objects, 120,624 phrases | 1,500 photos, 3,811 objects, 10,834 phrases | testA 750 photos, 5,657 phrases (people); testB 750 photos, 5,095 phrases (other objects) |
| Describe the scene (section 6) | COCO captions of the same photos, 5 per photo | 16,994 photos, 84,970 captions | 1,500 photos | 750 + 750 photos |

- **Sources.** `nlphuji/flickr30k`, `jxu124/refcoco`, `yerevann/coco-karpathy` (rows of the RefCOCO photos), and the
  19,994 COCO train2014 photos that RefCOCO uses (`scripts/prepare_data.py`). Nothing else from COCO is added.
  Train, val and test photos of RefCOCO do not overlap (asserted when the tables are built).
- **One image for every model.** Each photo is squashed to 512 × 512 (bilinear, as in the SigLIP 2 preprocessor) and
  stored once; our model and the ready model read the same pixels. Our encoder gets them as `(x/255 − 0.5)/0.5`
  (the SigLIP 2 normalisation), the ready model as `x/255` (the convention it was trained with; section 5 shows what
  happens with the wrong one). Because the photo is squashed, a box normalised by the width and height of the
  photo is also the box on the encoder grid.
- **What is chosen where.** Every choice (learning rates, connector, box format, decoding, checkpoint) is made on
  val. Flickr30k test and RefCOCO testA / testB are evaluated once, for the final models.
- **Hypotheses.** `HYPOTHESES.md` was written and committed block by block before the runs; outcomes were added
  after them.

## 2. Metrics, intervals and blind baselines

`src/ownvlm/boxes.py`, `src/ownvlm/metrics.py`, tests in `tests/`.

**Find the object.** The model answers with a box; IoU is computed in the pixel coordinates of the original photo.
Acc@0.5 is the share of phrases with IoU ≥ 0.5; an answer that cannot be parsed is a miss with IoU 0. We also report
the mean IoU (unparsed answers count as 0) and the share of unparsed answers.

*Why 0.5, and what it does to small objects.* The threshold comes from detection (PASCAL VOC): two annotators who
draw the same object agree with an IoU well above 0.5, so 0.5 means "the right object, roughly the right extent"
without punishing annotation noise. The price is that the same pixel error costs a small object much more: a shift
by d along a side of length w gives IoU = (w − d)/(w + d), so a hit needs d ≤ w/3. A 10-pixel shift leaves a
100 × 50 box at IoU 0.82 and drops a 20 × 20 box to 0.33 (Appendix 2, exercise 2, checked in
`tests/test_boxes.py::test_exercise2_overlap_and_shift`). Acc@0.5 therefore says little about how close the misses
are, which is why the mean IoU and the error analysis by box size are reported next to it.

**Describe the object.** The generated phrase is given to a find model (the listener, the same for every speaker),
and the phrase counts as correct if the listener's box has IoU ≥ 0.5 with the box that was described. Two listeners
are used: our three-task model (65.2% on human phrases) and the fine-tuned ready model (81.5%); section 6.4 shows
why one is not enough. BLEU-4 against the 2-3 reference phrases of the object is reported too; it is low for every
model because many different phrases single out the same object.

**Describe the scene.** BLEU-4 and CIDEr-D against the 5 reference captions. Both are our own implementations
(corpus-level BLEU with clipped counts and the closest reference length; CIDEr-D with n = 1..4, σ = 6) on lower-cased
tokens without punctuation; `tests/test_metrics.py::test_against_pycocoevalcap` checks that they give the same
numbers as the `pycocoevalcap` scorers on the same tokens. The tokenizer is a regular expression, not the PTB
tokenizer, so the numbers are comparable between our runs and only approximately with published ones.

**Confidence intervals.** One image has 7.2 phrases on average, and phrases of one image (often of one object) are
right or wrong together. The 95% interval is therefore a bootstrap over images (2,000 resamples of whole images,
`metrics.py::cluster_bootstrap`); the naive binomial interval is printed next to it. Two models are compared on the
same phrases with McNemar's exact test (`metrics.py::mcnemar_exact`), and, because McNemar also treats phrases as
independent, with a bootstrap over images of the paired difference (`scripts/compare.py`).

**Sanity tests** (`tests/test_boxes.py`): a perfect box gives IoU 1 and a hit; a shifted box gives the IoU computed
by hand; swapped corners are repaired by the parser and give the same IoU; an answer without four numbers is a miss
with IoU 0; an out-of-range number is clipped; a box of zero area has IoU 0. The numeric answers of the Appendix 2
exercises are tests too (`tests/test_boxes.py`, `tests/test_metrics.py`, `tests/test_model.py`).

**Blind baselines for finding.**

| Baseline | val Acc@0.5 | 95% CI, bootstrap over images | 95% CI, binomial | mean IoU |
|---|---|---|---|---|
| Best constant box, fitted on train: [0.09, 0.16, 0.70, 0.98] of the image, 50% of its area | 10.0 | [9.1, 11.0] | [9.5, 10.6] | 0.229 |
| Our fine-tuned model (section 6) with the image replaced by zeros | 12.6 | [11.6, 13.6] | [11.9, 13.2] | 0.271 |
| Our fine-tuned model with the photo of another val example | 8.0 | [7.2, 8.7] | [7.4, 8.5] | 0.199 |

The constant box maximises Acc@0.5 over the 120,624 train phrases (`scripts/blind_baselines.py`: a grid with step
0.05 and two local refinements). It is not a central box: it starts at the left edge and reaches the bottom, because
referred objects stand on the ground and an image with several similar objects rarely has one in the middle. Its
interval from the bootstrap over images is 1.76 times wider than the binomial one. The two model rows are the
language prior of the fine-tuned model itself: what it answers from the phrase when the photo carries no
information (section 7.1). Every later Acc@0.5 is read against these baselines: a model below about 13% is not
using the photo.

## 3. The model

`src/ownvlm/model.py`, `src/ownvlm/connectors.py`, `src/ownvlm/lora.py`.

| Part | What it is | Shape at its output | Parameters |
|---|---|---|---|
| Image encoder | `google/siglip2-base-patch16-512`, vision tower without the pooling head, frozen, no gradients | `[B, 1024, 768]` (32 × 32 patches, after the final LayerNorm) | 86.4M |
| Connector, baseline | pixel shuffle k = 4 (each 4 × 4 block of patch vectors concatenated) + one linear layer without bias | `[B, 64, 12288]` → `[B, 64, 960]` | 11.80M |
| Language model | `HuggingFaceTB/SmolLM2-360M-Instruct`: 32 layers, width 960, 15 query heads, 5 key/value heads of size 64, RoPE, tied input and output embeddings | `[B, T, 49152]` | 361.8M |

The sequence given to the LM is `<|im_start|>user\n` + 64 image tokens + prompt + `<|im_end|>\n<|im_start|>assistant\n`
+ answer + `<|im_end|>`: the chat template of SmolLM2 without the system message, as in nanoVLM. Image tokens are
written into the input embeddings at their positions; the loss is the cross-entropy on the answer tokens and the
closing `<|im_end|>` only (the LM head is applied to those positions only). The ready model additionally has its
own `<|global_image|>` token in front of the image tokens, as it was trained.

Precision: weights are kept in float32, the forward and backward passes run under bf16 autocast; the encoder runs
without gradients. AdamW, cosine schedule with 3% warm-up, gradient clipping at 1.0, batch 64.

Training regimes: `connector` (only the connector is trained), `lora` (connector + LoRA with r = 16, α = 32 on the
q, k, v, o projections of all 32 layers, 3.28M parameters, our own 40-line implementation), `full` (connector + all
LM weights). After a stage the LoRA update is merged into the LM weights, and the next stage adds a fresh one
(`src/ownvlm/runs.py`).

**Our version** differs from the baseline in the training regime only: LoRA with the same rank on the same
projections, but applied only at the positions of the 64 image tokens (`regime: lora_image`):

  h = W x + m · (α / r) · B A x,  m = 1 at image-token positions, 0 at text positions.

The idea is the visual expert of CogVLM with a low-rank update instead of a second set of weights. Text tokens go
through the frozen LM in all 32 layers; what changes is how the image tokens are transformed and, through their
keys and values, what the frozen text queries read from them. A prompt without an image is processed by the
original weights only, so the text behaviour of the LM is kept exactly (text KL = 0 by construction, measured as 0).
Why this version, and what it costs, is section 4.

| Version | Connector | Trained | Trainable parameters | Image tokens |
|---|---|---|---|---|
| Baseline | pixel shuffle 4 + linear | connector | 11.80M | 64 |
| Ours | pixel shuffle 4 + linear | connector + LoRA at image positions | 11.80M + 3.28M = 15.07M | 64 |
| Ready model (nanoVLM-460M-8k) | pixel shuffle 4 + linear | everything, on FineVision (not by us) | 460M | 64 |

## 4. Alignment on Flickr30k

Prompt for every model: "Provide a one-sentence caption for the provided image." (a prompt of the caption subsets
in the ready model's training data, so that the comparison of section 5 is not decided by an unfamiliar instruction).
Budget of a full run: 290,000 image-caption pairs, i.e. 2 passes over the 145,000 train pairs, 4,531 steps of 64.

### 4.1 Learning rates (val caption loss, 32,000 pairs per run)

| Connector lr (connector only) | 3e-4 | 1e-3 | **3e-3** | 1e-2 |
|---|---|---|---|---|
| val loss | 2.321 | 2.254 | **2.231** | 2.244 |

| LoRA lr (connector lr 3e-3) | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|
| val loss | 2.179 | 2.154 | 2.122 | 2.097 |
| text KL, nats per token | 0.083 | 0.208 | 0.374 | 0.602 |

The connector learning rate has a clear optimum. The LoRA loss keeps falling with the learning rate, and so does
the agreement with the original LM on text-only prompts: this trade-off decides the choice in 4.3.

### 4.2 Screening: one change at a time (80,000 pairs per run, val)

Loss is the cross-entropy on the caption tokens (nats per token, all 5 captions of the 1,014 val photos, interval
from a bootstrap over photos). The gaps are the loss with another val photo, with the 64 image tokens permuted, and
without image tokens, minus the loss with the true photo. Text KL is KL(original LM ‖ trained LM) per token on the
continuations of 64 text-only prompts (`src/ownvlm/text_prompts.txt`); top-1 is the share of positions where both
models prefer the same token. Captions are greedy.

| run                                                            |   image tokens |   trainable, M |   GPU-min |   loss | loss 95% CI    |   gap other |   gap permuted |   gap none |   BLEU-4 |   CIDEr |   words |   text KL |   top-1 agree |
|:---------------------------------------------------------------|---------------:|---------------:|----------:|-------:|:---------------|------------:|---------------:|-----------:|---------:|--------:|--------:|----------:|--------------:|
| pixel shuffle 4 + linear, connector only (baseline)            |             64 |           11.8 |       6.9 |  2.194 | [2.169, 2.219] |       1.357 |          0.01  |      1.272 |     28.7 |   0.694 |    11.3 |    0      |         100   |
| baseline, seed 1                                               |             64 |           11.8 |       6.9 |  2.195 | [2.170, 2.221] |       1.372 |          0.007 |      1.27  |     27.9 |   0.699 |    11.2 |    0      |         100   |
| pixel shuffle 4 + MLP                                          |             64 |           12.7 |       6.9 |  2.197 | [2.172, 2.222] |       1.344 |          0.016 |      1.269 |     29.1 |   0.699 |    11.2 |    0      |         100   |
| average pool 4 + MLP                                           |             64 |            1.7 |       6.9 |  2.219 | [2.195, 2.245] |       1.259 |          0.011 |      1.246 |     28.6 |   0.691 |    10.9 |    0      |         100   |
| pixel shuffle 2 + MLP (256 tokens)                             |            256 |            3.9 |      13.8 |  2.134 | [2.109, 2.161] |       1.401 |          0.015 |      1.331 |     31.1 |   0.764 |    11.3 |    0      |         100   |
| resampler, 64 queries, lr 3e-3                                 |             64 |           15.8 |       7.4 |  2.503 | [2.478, 2.528] |       0.76  |          0.005 |      0.963 |     20   |   0.376 |    10.6 |    0      |         100   |
| resampler, 64 queries, lr 3e-4                                 |             64 |           15.8 |       7.4 |  2.252 | [2.227, 2.278] |       1.251 |          0.084 |      1.213 |     28.7 |   0.679 |    10.8 |    0      |         100   |
| baseline + LoRA, lr 1e-4                                       |             64 |           15.1 |       7.5 |  2.136 | [2.111, 2.161] |       1.374 |          0.004 |      0.733 |     28.8 |   0.712 |    11.7 |    0.1482 |          84.1 |
| baseline + LoRA, lr 3e-4                                       |             64 |           15.1 |       7.8 |  2.11  | [2.086, 2.136] |       1.389 |          0.003 |      0.731 |     29.3 |   0.72  |    11.6 |    0.3037 |          78.3 |
| baseline + LoRA, lr 1e-3                                       |             64 |           15.1 |       7.6 |  2.075 | [2.051, 2.101] |       1.425 |          0.002 |      0.754 |     30.9 |   0.748 |    11.4 |    0.4475 |          74.4 |
| baseline + LoRA, lr 3e-3                                       |             64 |           15.1 |      12   |  2.057 | [2.032, 2.082] |       1.469 |          0.002 |      0.776 |     30.5 |   0.747 |    11.4 |    0.8342 |          68.2 |
| MLP + LoRA, lr 3e-3                                            |             64 |           16   |       7.6 |  2.086 | [2.061, 2.112] |       1.435 |          0.002 |      0.728 |     30.9 |   0.764 |    11.3 |    1.0136 |          64.6 |
| MLP + full LM, lr 5e-5                                         |             64 |          374.5 |       8.2 |  2.049 | [2.024, 2.075] |       1.379 |          0.002 |      0.711 |     31.1 |   0.775 |    11.4 |    0.4297 |          75.5 |
| baseline + LoRA at image positions, lr 1e-3                    |             64 |           15.1 |       8.3 |  2.135 | [2.111, 2.160] |       1.413 |          0.005 |      1.33  |     29.5 |   0.731 |    11.5 |    0      |         100   |
| baseline + LoRA at image positions, lr 3e-3                    |             64 |           15.1 |       8   |  2.126 | [2.101, 2.152] |       1.438 |          0.004 |      1.339 |     30   |   0.736 |    11.3 |    0      |         100   |
| baseline + LoRA at image positions, lr 1e-2                    |             64 |           15.1 |       8   |  4.211 | [4.176, 4.248] |       0.153 |          0.026 |     -0.746 |     10.3 |   0.07  |     9.8 |    0      |         100   |
| baseline + LoRA at image positions, attention and MLP, lr 3e-3 |             64 |           20.5 |      11.6 |  2.116 | [2.092, 2.141] |       1.438 |          0.004 |      1.352 |     30.5 |   0.747 |    11.4 |    0      |         100   |

![Screening curves](results/figures/screening.png)

What the screening says (noise: the baseline with another seed differs by 0.001 in loss and 0.8 in BLEU-4):

- **The connector is not the bottleneck.** An MLP instead of the linear layer changes nothing (2.197 against 2.194).
  Average pooling loses 0.02 with 7.5 times fewer parameters. The connector-only baseline already reaches BLEU-4
  28.7 after 80k pairs: the frozen LM reads 64 projected SigLIP 2 vectors well.
- **A query-based connector needs its own learning rate and still trails.** The resampler at the baseline's 3e-3 is
  0.31 worse; at 3e-4 it is 0.06 worse with the same BLEU-4.
- **256 tokens give the best captions of all connector-only versions** (loss −0.06, BLEU-4 +2.4, CIDEr +0.07) for
  twice the GPU-minutes.
- **Training the LM helps and costs text behaviour.** LoRA lowers the loss by 0.06-0.14 depending on the learning
  rate, full fine-tuning by 0.14; the text KL grows to 0.15-0.83 (0.43 for the full LM). For scale, the ready model,
  whose LM was trained on 24M multimodal samples, has 0.28. With LoRA the gap(no image) falls from 1.27 to about
  0.75: a part of the gain is the caption style learned inside the LM, which helps even without the photo.
- **LoRA at the image positions keeps the text behaviour exactly and keeps half of the gain.** Text KL 0.000 and
  100% top-1 agreement at every learning rate; at 3e-3 the loss falls by 0.067 (49% of plain LoRA's 0.137) and
  BLEU-4 rises by 1.3 of plain LoRA's 1.8; gap(no image) stays at the baseline level (1.34). Its learning rate is
  bracketed: 1e-3 is worse, 1e-2 diverges.
- **For captions the LM reads the image tokens as a bag.** Permuting the 64 tokens costs 0.002-0.016 nats for every
  pixel-shuffle version. Only the resampler, whose queries have learned roles, notices the order (0.084). Section 7
  shows that this changes completely once the model has to answer with coordinates.

### 4.3 Choosing our version (rule fixed before the screening, `HYPOTHESES.md`, block 2)

Lowest val loss among the screening runs with (a) at most 1.3 times the GPU-minutes of the baseline and (b) text KL
at most 0.1. Constraint (b) removes every plain LoRA run and the full LM; constraint (a) removes 256 tokens (2.0
times) and the image-position LoRA that also adapts the MLP projections (1.68 times). The best of the rest is
**pixel shuffle 4 + linear with LoRA at the image positions, lr 3e-3** (1.16 times the baseline GPU-minutes). The
threshold 0.1 was set before any text KL had been measured and turned out stricter than the ready model itself
(0.28); we kept the rule as written. A plain-LoRA version at the full budget is trained too, as a reference for what the
rule gives up in caption quality (section 4.4).

### 4.4 Full budget (290,000 pairs, same data, val)

| run                              |   image tokens |   trainable, M |   GPU-min |   loss | loss 95% CI    |   gap other |   gap permuted |   gap none |   BLEU-4 |   CIDEr |   words |   BLEU-4 beam 3 |   CIDEr beam 3 |   text KL |   top-1 agree |
|:---------------------------------|---------------:|---------------:|----------:|-------:|:---------------|------------:|---------------:|-----------:|---------:|--------:|--------:|----------------:|---------------:|----------:|--------------:|
| baseline: linear, connector only |             64 |           11.8 |      24.8 |  2.168 | [2.142, 2.195] |       1.541 |          0.009 |      1.297 |     28.9 |   0.724 |    11.3 |            30.4 |          0.766 |    0      |         100   |
| linear + LoRA                    |             64 |           15.1 |      27.2 |  2.01  | [1.985, 2.037] |       1.706 |          0.002 |      0.86  |     32.1 |   0.812 |    11.5 |            32.6 |          0.832 |    1.1115 |          61.8 |
| ours                             |             64 |           15.1 |      28.7 |  2.085 | [2.060, 2.111] |       1.624 |          0.006 |      1.38  |     30.9 |   0.788 |    11.6 |            32.1 |          0.821 |    0      |         100   |
| ready model (no training here)   |             64 |            0   |       0   |  2.438 | [2.412, 2.466] |       1.298 |          0.017 |      0.845 |     14.3 |   0.234 |    24   |            15.2 |          0.261 |    0.276  |          78.7 |

![Alignment curves](results/figures/alignment.png)

Both versions saw the same 290,000 pairs. GPU-minutes on one RTX 4090: 24.8 for the baseline and 28.7 for ours
(+16%: the extra forward and backward through the low-rank matrices). Beam search with 3 beams adds 1.2-1.5 BLEU-4
on val for both and is the decoding used for the test numbers; greedy numbers are kept in the tables.

**What the text-KL limit kept out.** The plain-LoRA reference has the best captions of the table (val loss 2.010)
and a text KL of 1.11 with 61.8% top-1 agreement. Asked "Explain in two sentences why the sky is blue." it answers
"A man in a blue shirt is standing in front of a blue sky."; asked for a haiku about autumn rain, "A man in a red
shirt is walking through the rain." Its LM has become a captioner. Our version gives the answers of the original
SmolLM2, token for token (`results/align_*/text_kl.json`).

**How much of the gap comes from the connector?** None. Our version and the baseline have the same connector, so the
whole gap (−0.083 in val loss, +2.0 BLEU-4, +0.064 CIDEr) comes from the training regime; and the screening shows
that changing the connector alone at the same number of tokens would not have opened a gap (MLP +0.003, pooling
+0.025, resampler +0.058 in loss, all not better than the linear layer).


## 5. The ready model: same architecture, different data

`lusxvr/nanoVLM-460M-8k` has the same encoder, the same LM, pixel shuffle k = 4 + one linear layer and 64 image
tokens, and all three parts were trained on FineVision (24M samples). We do not use the nanoVLM code at run time:
`src/ownvlm/nanovlm.py` copies its weights into the same `VLM` class as our model (the vision tower into
`SiglipVisionModel`, the LM with its 66 extra tokens into `LlamaForCausalLM`, the projection into our
`ShuffleLinear`), so both models go through one training and evaluation code path.
`scripts/check_ready_port.py` compares the port with the reference modules of the nanoVLM repository
(commit 4e0c096) on the same inputs: the image tokens and the logits are identical, maximum absolute difference 0.0
(`results/blind/ready_port_check.json`). It is used with one 512 × 512 image, without image splitting: the image
string is its `<|global_image|>` token and 64 image tokens.

### 5.1 Flickr30k test (1,000 photos, 5,000 captions), same prompt, no training of the ready model

| Model | decoding | loss | BLEU-4 | CIDEr | words | gap another image | gap permuted | gap no image | text KL |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (connector only) | greedy | 2.150 | 29.5 | 0.739 | 11.1 | 1.594 | 0.008 | 1.318 | 0.000 |
| Baseline (connector only) | 3 beams | 2.150 | 31.0 | 0.793 | 11.6 | 1.594 | 0.008 | 1.318 | 0.000 |
| Ours (LoRA at image positions) | greedy | 2.065 | 31.0 | 0.770 | 11.4 | 1.681 | 0.004 | 1.402 | 0.000 |
| Ours (LoRA at image positions) | 3 beams | 2.065 | 32.0 | 0.819 | 11.9 | 1.681 | 0.004 | 1.402 | 0.000 |
| Plain LoRA reference | greedy | 1.988 | 32.2 | 0.808 | 11.4 | 1.776 | 0.001 | 0.884 | 1.112 |
| Plain LoRA reference | 3 beams | 1.988 | 33.0 | 0.859 | 12.3 | 1.776 | 0.001 | 0.884 | 1.112 |
| Ready model, no training | greedy | 2.427 | 14.5 | 0.236 | 23.5 | 1.331 | 0.015 | 0.862 | 0.276 |
| Ready model, no training | 3 beams | 2.427 | 15.2 | 0.259 | 23.3 | 1.331 | 0.015 | 0.862 | 0.276 |

- **In caption metrics our models are far ahead, and this measures style, not sight.** The ready model writes
  captions twice as long (23.5 words against 11.1-11.4; the references have 12.4 on average) with details the
  references do not mention; CIDEr-D punishes the length directly. Its loss on the reference captions is 0.28-0.36
  nats higher for the same reason. Our models were trained on exactly this caption style.
- **The prompt matters for the ready model** (val, greedy): the common prompt gives BLEU-4 14.3 and CIDEr 0.234;
  "Describe the image briefly." gives 6.3 and 0.002 (a paragraph of 42 words); "Write a short caption for this
  image." 11.5 and 0.258; "What is shown in this image? Answer in one short sentence." 14.4 and 0.366. No prompt
  brings it near the models trained on Flickr30k.
- **The visual gaps do not show that the ready model looks at the photo more.** Its gap(another image) is 1.33,
  below our baseline (1.59) and our version (1.68); its permutation gap is as close to zero as ours (0.015). On
  captions all three models read the image tokens as a bag, and a model whose loss with the true photo is lower has
  more to lose from a wrong photo.
- **Its LM has moved away from SmolLM2 further than ours.** Text KL 0.276 and 78.7% top-1 agreement with the
  original LM on text-only prompts, against exactly 0 and 100% for both of our versions.
- **Input convention.** The ready model was trained on pixels in [0, 1] without the SigLIP normalisation.
  Fed with SigLIP-normalised pixels instead, its val loss rises from 2.44 to 3.20 and BLEU-4 falls from 14.3 to 3.8
  (`results/ready/*_siglip_norm.json`): the loss is then only 0.09 below the loss without any image. Each model
  gets the convention it was trained with; the pixels before normalisation are the same.

### 5.2 Architecture or data?

*Between our two versions* the connector is the same, so the connector explains none of the gap (section 4.4).

*Between our baseline and the ready model* the architecture is identical, so everything comes from training: far
more data, other tasks, and the fact that the encoder and the LM were trained too. On Flickr30k this "data gap" has
the opposite sign to what one expects (BLEU-4 31.0 against 15.2 with 3 beams, in favour of the baseline), because
the benchmark rewards the caption style of its own training set. The honest measurement of what the data gives is section 6:
both models are fine-tuned with one recipe on the same RefCOCO photos, and there the ready model is ahead.
In numbers: the connector explains 0 of the gap between our versions; the training regime gives 0.083 nats and
2 BLEU-4 points on Flickr30k; the data and the training of all three parts give 16.3 points of Acc@0.5 on RefCOCO
val after the same fine-tuning, where our two alignments differ by 0.0.

### 5.3 What the ready model has seen

`models/config.py` of nanoVLM names the training set: `HuggingFaceM4/FineVision`. Its 185 subsets were checked by
name and by a full-text search of the dataset viewer (`results/blind/ready_training_data.json`):

- **Flickr30k captions: not found.** There is no Flickr30k caption subset, so the Flickr30k test captions are new
  to it. This makes the comparison of 5.1 zero-shot for the ready model and in-domain for ours.
- **COCO photos: many subsets** (LLaVA-Instruct-150K, ShareGPT4V-COCO, VQAv2, A-OKVQA, COCO-QA, COCO-Text,
  Visual7W, VSR, LVIS-Instruct4V, TallyQA and others). RefCOCO is built on COCO train2014, including its val, testA
  and testB photos, so the ready model has very probably seen our test photos with other annotations.
- **Our two object tasks, in another box format.** The `cambrian(filtered)_processed` subset contains the LLaVA
  grounding instructions: 974 conversations match "Please provide the bounding box coordinate of the region this
  sentence describes: ..." with answers like `[0.68, 0.4, 0.71, 0.43]`, and 1,094 match "Please provide a short
  description for this region: [0.22, 0.82, 0.6, 1.0]." So the ready model was trained to find a region by a phrase
  and to describe a region in a box, with boxes as four floats in [0, 1].
  Asked in exactly that format without any fine-tuning (the LLaVA instruction, one 512 × 512 image, up to 64 new
  tokens), the released model keeps the format and misses the object: 95.8% of the answers are a sentence like
  `The bounding box coordinates for the region describing the front elephant are [0.45, 0.35, 0.55, 0.45].`, 2.4%
  have no four numbers at all (they start a step-by-step explanation and run out of tokens), and the boxes are
  small generic squares: 18% have zero area. Acc@0.5 is 3.9% [3.3, 4.5] and mean IoU 0.09, below the constant box
  (`results/ready/refcoco_val_find_native.json`). The grounding conversations are about 2,000 of 24M samples and
  left no usable zero-shot skill in this setting; what the ready model brings to section 6 is a better start for
  the fine-tuning, not a ready answer.

What this means: a part of the ready model's advantage in section 6 is not "more data of a general kind" but
earlier exposure to the same task family and probably to the same photos, which our rules forbid for our own model
(no extra COCO-based data). Its test numbers are an upper reference, not a like-for-like competitor.

## 6. Fine-tuning: find an object, describe an object, describe the scene

### 6.1 Three tasks as text generation

| Task | Prompt after the image tokens | Answer | Train examples |
|---|---|---|---|
| Find | `Find the object: {phrase}` | `[x1, y1, x2, y2]` | 120,624 (one per phrase) |
| Describe the object | `Describe the object in the box [x1, y1, x2, y2] with a short phrase.` | the phrase | 120,624 |
| Describe the scene | `Provide a one-sentence caption for the provided image.` (the alignment prompt) | a COCO caption | 84,970 |

The three example lists are concatenated and shuffled; one pass over the mixed stream is 326,218 examples. The scene
task keeps the alignment prompt on purpose: the forgetting test of 6.6 asks the fine-tuned model the same question
on Flickr30k that it was aligned with.

### 6.2 Box format and parser

A coordinate is written on a 0-999 grid, x' = ⌊1000 · x / W⌋ and y' = ⌊1000 · y / H⌋, zero-padded to three digits:
`[120, 075, 320, 200]`. SmolLM2 splits every digit, comma, space and bracket into its own token, so a box is always
20 tokens, and the hundreds, tens and units of each coordinate are always at the same positions. An answer is decoded
at the centre of the grid cell, so the rounding error is at most half a cell (0.25 px for a 500 px side).

The parser (`boxes.py::parse_box`) takes the first four integers of the answer and records what it had to repair:

| Case | What the parser does |
|---|---|
| extra text around the box, or more than four numbers | uses the first four numbers, flags `extra_text` / `extra_numbers` |
| fewer than four numbers | no box: a miss with IoU 0, flag `missing` |
| a number above 999 | clipped to 999, flag `out_of_range` |
| swapped corners (x1 > x2 or y1 > y2) | sorted, flag `swapped` |
| zero width or height | kept (IoU 0 with anything), flag `empty` |

How often each case happens for the final models is in 6.4.

**Digits or location tokens?** The alternative is 1,000 new tokens `<loc000>` ... `<loc999>`, 4 tokens per box,
with new rows in the tied embedding matrix (0.96M parameters, initialised from the digit embeddings and trained
while the rest of the matrix stays frozen). Two probes with the same start, data and budget (find only, 96,000
examples from the 80k-pair baseline alignment) compare them on val:

| Box format | LoRA lr 1e-3: Acc@0.5 | unparsed | LoRA lr 3e-3: Acc@0.5 | unparsed |
|---|---|---|---|---|
| Digits, 20 tokens | 32.9 | 0.0% | **39.8** | 0.0% |
| Location tokens, 4 tokens | 33.5 | 13.5% | 20.5 (loss spike) | 0.0% |

At lr 1e-3 the two formats are level (McNemar p = 0.21), but 13.5% of the location-token answers are incomplete:
the model writes a digit where a location token should be, for example `<loc236><loc608>4<loc999>` (the new rows
were initialised from the digit embeddings). The 20.5% at lr 3e-3 is not a fair measurement of the format: that run
was hit by a loss spike (the training loss jumped by 2.4 around step 500; the instability of this learning rate is
the subject of 6.4) and was not repeated. So the evidence is the left half of the table: equal accuracy, and a
failure mode that digits do not have. A digit is one of 10 classes that the LM already knows and sees 12 times per
box; each of the 1,000 new tokens is the target about 480 times in the whole probe and has to be learned from
scratch, with neighbouring cells sharing nothing. **Digits are used everywhere below.** The price is speed: 21
decoding steps per box instead of 5.

### 6.3 Recipe, chosen on val

Connector + LoRA (r = 16, α = 32, q/k/v/o of all 32 layers, plain LoRA at every position), encoder frozen, AdamW,
cosine schedule, batch 64, 326,000 examples per run (5,093 steps). The probes below are find-only runs of 96,000
examples from the 80k-pair baseline alignment (`results/ftlr_*`, `results/ftconn_3e-3`, `results/probe_*`):

| Choice | Values tried (val Acc@0.5) | Chosen |
|---|---|---|
| LoRA learning rate | 3e-4: 25.8, 1e-3: 32.9, **3e-3: 39.8** (seed 1, run later: 25.9), 1e-2: 8.5 | 3e-3 |
| Connector learning rate | **3e-4: 39.8**, 3e-3: 35.8 | 3e-4 |
| Box format | lr 1e-3: digits 32.9, location tokens 33.5 with 13.5% unparsed answers | digits |
| Flip augmentation with swapped words, p = 0.5 | off 32.9, on 32.8 (lr 1e-3, McNemar p = 0.72) | off |

The same recipe is used for the three-task runs of 6.4, including the ready model.

**What a 1,500-step probe could not show.** The LoRA learning rate was picked on one seed of a short find-only
probe. Two things appeared later: at lr 3e-3 the training has loss spikes that a full find-only run does not
survive (6.4), and the deciding probe itself does not repeat: with seed 1 the same lr 3e-3 probe has a loss jump of
1.9 at step 180 and ends at 25.9 instead of 39.8, below the 32.9 of lr 1e-3. The choice between 1e-3 and 3e-3 was
inside the seed noise of the probe. The three-task runs were made with the recipe as it was fixed here, the numbers
of sections 7-9 belong to them, and 6.4 measures what the choice cost and where it was right.

### 6.4 The runs (val: 1,500 photos, 10,834 phrases, 3,811 objects)

| Run | LoRA lr | find Acc@0.5 [95% CI, images] | find mean IoU | describe: listener Acc@0.5 | describe BLEU-4 | scene BLEU-4 | scene CIDEr | largest loss jump | GPU-min |
|---|---|---|---|---|---|---|---|---|---|
| Ours, three tasks | 3e-3 | 65.2 [63.6, 66.7] | 0.557 | 64.3 | 15.9 | 33.5 | 1.091 | 0.26 | 36.2 |
| Ready model, three tasks | 3e-3 | 81.5 [80.2, 82.9] | 0.684 | 66.1 | 17.1 | 37.6 | 1.223 | 2.62 | 29.8 |
| Baseline alignment, three tasks | 3e-3 | 65.2 [63.6, 66.7] | 0.559 | 65.9 | 14.7 | 33.2 | 1.075 | 0.56 | 29.6 |
| Ours, find only (collapsed) | 3e-3 | 11.4 [10.5, 12.4] | 0.230 | – | – | – | – | 5.57 | 34.2 |
| Ours, find only | 1e-3 | 73.5 [72.0, 74.9] | 0.614 | – | – | – | – | 0.03 | 34.6 |
| Ours, three tasks | 1e-3 | 59.9 [58.4, 61.5] | 0.525 | – | – | – | – | 0.13 | 35.3 |

- **The ready model is 16.3 points ahead with the same recipe** (81.5 against 65.2 Acc@0.5, McNemar p < 1e-270 on
  the same phrases), and ahead on the two describing tasks too. Section 9 shows where.
- **After the full fine-tuning the alignment regime no longer matters for finding.** Our version and the baseline
  alignment end at 65.2 and 65.2 (939 phrases right only for ours, 933 only for the baseline, p = 0.91), with the
  same val loss curve from the first evaluation on. Fine-tuning trains a LoRA on the whole LM anyway.
- **The parser had almost nothing to repair.** All 10,834 val answers of each three-task model are clean
  `[ddd, ddd, ddd, ddd]` boxes: no extra text, no missing numbers, no swapped corners, no empty boxes. The
  find-only model at lr 1e-3 has 1 answer with swapped corners on val (2 with extra text and 3 with swapped corners
  on the two test splits together), the GRPO model 3 answers with extra text. The repair cases appear in numbers
  only in runs that went wrong: 13.5% incomplete answers with location tokens (6.2), 1.8% of answers with extra
  text at LoRA lr 1e-2, and a few answers without four numbers in the collapsed runs (0.03-0.04%).
- **Intervals.** The bootstrap over images gives intervals 1.74-1.84 times wider than the binomial formula
  (65.2 [63.6, 66.7] against [64.3, 66.1]).
- **Describing objects: the listener decides what the metric can see** (val, 3,811 objects, one generated phrase
  each, 2.6 words on average against 3.6 in the references):

  | Speaker | found by our three-task model | found by the fine-tuned ready model | BLEU-4 |
  |---|---|---|---|
  | Ours, three tasks | 64.3 | 74.8 | 15.9 |
  | Baseline alignment, three tasks | 65.9 | 76.6 | 14.7 |
  | Ready model, three tasks | 66.1 | 81.2 | 17.1 |
  | Human phrases (the listener's own find accuracy, per phrase) | 65.2 | 81.5 | |

  With our model as the listener every speaker lands at the listener's own accuracy on human phrases, 64-66%: the
  metric is capped by the listener and the speakers differ by under 2 points. With the stronger listener they come
  apart: the ready model's phrases are found 6.4 points more often than ours ([5.2, 7.5] over images, McNemar
  p = 1e-26) and are as good as human phrases for it (81.2 against 81.5), while ours lose about 7 points to human
  phrases. The ready model listens to its own phrases here, which may favour it; but the order of the speakers is
  the same under both listeners. The baseline alignment describes slightly better than our version under both
  (+1.6 and +1.8 points, p = 0.004 and 0.0002): the one place where the two alignments differ after the fine-tuning.

**The find-only run: the recipe is unstable, and the other tasks hide it.** With the recipe of 6.3 the find-only
run collapsed. Its training loss was 1.06 at step 540, 3.8 at step 560, and never came back; the run ends at 11.4%,
and section 7.1 shows what kind of model that is: 10.7% with another photo and 11.3% with permuted tokens, an
image-blind model at the level of the constant box. A second seed had the same onset (find loss on val 1.07 at step
500 and 1.26 at step 1,000, gradient norm 4.4 against 0.12) and was stopped there to save the budget; its end point
is unknown. Looking back, loss jumps at LoRA lr 3e-3 are the rule (the largest jump of the training loss above its
running minimum, after step 100):

| run                                       |   steps |   largest loss jump |   largest gradient norm |   val Acc@0.5 |
|:------------------------------------------|--------:|--------------------:|------------------------:|--------------:|
| ours, three tasks                         |    5093 |                0.26 |                     2.3 |          65.2 |
| ready model, three tasks                  |    5093 |                2.62 |                    17.9 |          81.5 |
| baseline alignment, three tasks           |    5093 |                0.56 |                     3.2 |          65.2 |
| ours, find only, LoRA lr 3e-3 (collapsed) |    5093 |                5.57 |                 14902.4 |          11.4 |
| ours, find only, LoRA lr 1e-3             |    5093 |                0.03 |                     0.3 |          73.5 |
| ours, three tasks, LoRA lr 1e-3           |    5093 |                0.13 |                     0.3 |          59.9 |

All three three-task runs have jumps (the ready model one of 2.6 at step 180) and recover from each. Of the
fourteen find-only probes at this learning rate (6.3 and 6.5) three have a jump of about 2 and end far below their
level (average pooling 14.9, location tokens 20.5, the baseline start with seed 1 25.9), eight have jumps of
0.1-0.7 and three are smooth; the probe that chose the learning rate happened to be one of the smooth ones, and the
next value of the grid, 1e-2, loses the run completely (8.5%). A find-only batch is 64
answers of the same 21-token form, so one bad step moves every example of the next batch the same way; in the
mixed stream two thirds of each batch are phrases and captions, whose gradients do not depend on the digit
positions. This is an explanation we did not test.

**Find only against three tasks at a learning rate where both are stable.** The pair was repeated at LoRA lr 1e-3
with nothing else changed (`HYPOTHESES.md`, block 3b). Both runs are smooth (largest loss jump 0.03 and 0.13).

| LoRA lr | Three tasks, val Acc@0.5 | Find only, val Acc@0.5 | Difference on the same phrases |
|---|---|---|---|
| 3e-3 (recipe) | 65.2 [63.6, 66.7] | 11.4 (collapsed) | – |
| 1e-3 | 59.9 [58.4, 61.5] | **73.5** [72.0, 74.9] | +13.6 [12.4, 14.7]; 1,956 phrases right only for find only, 486 only for three tasks; McNemar p = 7e-208 |

- **At an equal budget the other two tasks cost finding 13.6 points.** They do not help it. The find-only run
  spends all 326,000 examples on boxes (2.7 passes over the find phrases); the three-task run spends 37% of them
  (one pass). What these runs cannot separate is whether a describe or caption example is useless for finding or
  merely worth less than a find example: there is no find-only run with exactly one pass.
- **The learning rate of the recipe was right for three tasks and wrong for find only.** Three tasks give 65.2 at
  3e-3 and 59.9 at 1e-3 (+5.3 [4.4, 6.3] on the same phrases, p = 1e-39): for the mixed stream the higher rate is
  better, as the short probe said. The find-only stream does not survive it.
- **The find-only model at lr 1e-3 is our best find model:** 8.3 points above the three-task model of the recipe
  ([7.2, 9.3], p = 1e-88) and 8.1 below the ready model ([7.0, 9.1], p = 1e-87). It is also a model that can do
  nothing else: it answers every prompt with a box (6.6).
- **The loss does not show any of this.** The find loss on val is 0.941 for the find-only model, 0.942 for the
  three-task model at 3e-3 and 0.963 at 1e-3; the first two differ by 8.3 points of Acc@0.5. The find-only loss even
  turns up after step 3,500 (0.927 → 0.941), which looks like overfitting, in the run with the highest accuracy of
  all our models. Models were therefore compared by Acc@0.5 on val, not by the validation loss of the curve.

![Fine-tuning curves](results/figures/finetune.png)

### 6.5 Which choice of the alignment survives the fine-tuning?

The same find-only probe (96,000 examples, the recipe of 6.3) is started from different alignments, all trained on
the same 80,000 caption pairs (`results/tp_*`):

| start                                                    |   caption val loss of the start |   find Acc@0.5 | 95% CI, images   |   mean IoU |   unparsed, % |   largest loss jump |   GPU-min |
|:---------------------------------------------------------|--------------------------------:|---------------:|:-----------------|-----------:|--------------:|--------------------:|----------:|
| no alignment (random linear connector)                   |                                 |           37.6 | [36.2, 39.0]     |      0.385 |          0    |                0.67 |       9.1 |
| pixel shuffle 4 + linear, connector only (baseline)      |                           2.194 |           39.8 | [38.3, 41.3]     |      0.4   |          0    |                0.02 |       8.6 |
| baseline, seed 1                                         |                           2.194 |           25.9 | [24.5, 27.1]     |      0.314 |          0    |                1.93 |       9.2 |
| pixel shuffle 4 + MLP                                    |                           2.197 |           54.7 | [53.1, 56.2]     |      0.49  |          0    |                0.12 |       9.1 |
| average pool 4 + MLP (collapsed)                         |                           2.219 |           14.9 | [13.8, 15.9]     |      0.225 |          0.03 |                2.64 |       9.1 |
| average pool 4 + MLP, seed 1                             |                           2.219 |           49.8 | [48.3, 51.3]     |      0.465 |          0    |                0.04 |       8.5 |
| resampler, 64 queries                                    |                           2.252 |           32.2 | [30.8, 33.6]     |      0.349 |          0    |                0.65 |       9.1 |
| pixel shuffle 2 + MLP (256 tokens)                       |                           2.134 |           58.1 | [56.6, 59.7]     |      0.515 |          0    |                0.16 |      18   |
| baseline + LoRA                                          |                           2.057 |           51.7 | [50.2, 53.2]     |      0.48  |          0    |                0.23 |      14   |
| baseline + LoRA at image positions (ours)                |                           2.126 |           60   | [58.4, 61.5]     |      0.527 |          0    |                0.02 |       9.6 |
| baseline + LoRA at image positions (ours), seed 1        |                           2.126 |           53.2 | [51.7, 54.7]     |      0.488 |          0    |                0.3  |      10.5 |
| ours, image-position adapters removed before fine-tuning |                           2.126 |           40.5 | [39.1, 42.0]     |      0.403 |          0    |                0.32 |       8.5 |

- **Our alignment is a faster start for boxes than the baseline alignment, in both seeds.** Our version gives
  60.0 and 53.2, the baseline 39.8 and 25.9; the lower seed of ours is 13.4 points above the higher
  seed of the baseline (McNemar p = 2e-166 on the same phrases).
- **The seed spread is large, so the finer ranking is not established.** Two seeds of one probe differ by 6.8
  points for our start and by 13.9 for the baseline; each time the lower run is the one with the larger loss jump
  (0.30 against 0.02, and 1.93 against 0.02). Our version against 256 tokens (60.0 and 58.1), plain LoRA (51.7) or
  the MLP connector (54.7) are single runs inside that spread, and so are the statements about geometry: the
  resampler (32.2) lies between the two seeds of the linear connector, and average pooling with an MLP (49.8; its
  other seed collapsed to 14.9) is 4.9 points below pixel shuffle with the same MLP.
- **The best captioner is not a better start for boxes.** Plain LoRA has the lowest caption loss of the 64-token
  versions (2.057) and gives 51.7, no more than our version (2.126) in either seed; the MLP connector, with the
  baseline's caption loss (2.197 against 2.194), gives 54.7 against the baseline's 39.8 and 25.9. Caption loss does
  not rank the starts.
- **What helps in our version are the adapters, not the connector.** With the image-position adapters removed
  before the fine-tuning (same connector) the probe gives 40.5, the level of the baseline's better seed.
- **An aligned connector alone is not measurably better than a random one here.** No alignment at all gives 37.6,
  between the two seeds of the baseline alignment.
- **And all of it is about speed, not about the end point.** In the full runs of 6.4 (3.4 times more examples,
  three tasks) our version and the baseline end at the same 65.2.

### 6.6 Forgetting: Flickr30k test before and after the fine-tuning (same prompt, greedy)

| model       | stage                                |   caption loss |   gap other |   BLEU-4 |   CIDEr |   words |
|:------------|:-------------------------------------|---------------:|------------:|---------:|--------:|--------:|
| ours        | after alignment                      |          2.065 |       1.681 |     31   |   0.77  |    11.4 |
| ours        | after three tasks                    |          2.305 |       1.5   |     24.9 |   0.638 |    10.1 |
| ours        | after find only, lr 1e-3             |          4.199 |       1.027 |      0   |   0     |     4   |
| ours        | after find only, lr 3e-3 (collapsed) |         35.877 |      -0.006 |      0   |   0     |     4   |
| baseline    | after alignment                      |          2.15  |       1.594 |     29.5 |   0.739 |    11.1 |
| baseline    | after three tasks                    |          2.339 |       1.451 |     24.4 |   0.628 |    10.1 |
| ready model | as released                          |          2.427 |       1.331 |     14.5 |   0.236 |    23.5 |
| ready model | after three tasks                    |          2.194 |       1.526 |     27.1 |   0.714 |    10   |

- Our version loses 6.1 BLEU-4 points and 0.24 nats after the three-task fine-tuning, the baseline 5.1 and 0.19.
  The captions become shorter (11.4 → 10.1 words): the scene task teaches the plainer COCO style under the same
  prompt. The gap(another image) stays large (1.50), so the model still reads the photo; a part of the "forgetting"
  is a change of style, measured against Flickr references.
- The ready model moves the other way: BLEU-4 14.5 → 27.1, CIDEr 0.24 → 0.71, loss 2.43 → 2.19. It had no short
  caption style before, and COCO captions are much closer to Flickr30k captions than its own long descriptions.
- The find-only model (lr 1e-3) forgets the caption task as a behaviour: asked for a caption it answers with a box
  (`[050, 076, 832, 988]`), so BLEU-4 and CIDEr are 0, and the loss of the reference captions rises from 2.07 to
  4.20. Its gap(another image) is still 1.03 nats: the likelihood of the true caption still depends on the photo.
  The model has not lost the image, it has lost every answer that is not a box. The collapsed find-only run (lr
  3e-3) is a different thing: loss 35.9 and a gap of −0.006, nothing is left.

## 7. Does the model look at the image?

### 7.1 Visual gaps on the find task (val Acc@0.5, 95% interval over images)

| run                                       | true image        | another image    | permuted tokens   | zero image        |   constant box |
|:------------------------------------------|:------------------|:-----------------|:------------------|:------------------|---------------:|
| ours, three tasks                         | 65.2 [63.6, 66.7] | 8.0 [7.2, 8.7]   | 47.1 [45.7, 48.6] | 12.6 [11.6, 13.6] |             10 |
| ready model, three tasks                  | 81.5 [80.2, 82.9] | 7.5 [6.7, 8.3]   | 72.6 [71.1, 74.1] | 9.6 [8.8, 10.5]   |             10 |
| baseline alignment, three tasks           | 65.2 [63.6, 66.7] | 8.5 [7.7, 9.4]   | 43.9 [42.5, 45.3] | 14.2 [13.3, 15.2] |             10 |
| ours, find only, LoRA lr 1e-3             | 73.5 [72.0, 74.9] | 7.5 [6.8, 8.3]   | 52.7 [51.2, 54.1] | 13.2 [12.2, 14.1] |             10 |
| ours, find only, LoRA lr 3e-3 (collapsed) | 11.4 [10.5, 12.4] | 10.7 [9.8, 11.7] | 11.3 [10.4, 12.3] | 12.8 [11.8, 13.9] |             10 |

- **Without the right photo the models are at or below the blind baselines.** With another photo our model gets
  8.0%, below the constant box (10.0%): it answers confidently for the photo it sees. With a zero image it gets
  12.6%; 43% of its answers are then the whole image `[000, 000, 999, 988]`, a fallback for an input it never saw,
  which is why zeros are a weak test. The phrase alone helps a little: 14.7% on phrases with "left" or "right"
  against 10.6% on the others.
- **Permuting the image tokens costs 18 points, not everything** (65.2 → 47.1; the ready model 81.5 → 72.6). For
  captions the permutation cost 0.01 nats; for boxes the order matters, but most of the position information
  survives the shuffle, so it must travel inside the tokens: SigLIP adds position embeddings to the patches, and
  the projection keeps them. The LM reads "where" partly from the content of a token and only partly from its
  place in the sequence. The ready model, whose encoder was trained together with the LM, depends on the order
  least.
- **The find-only model (LoRA lr 1e-3, section 6.4) shows the same picture at a higher level:** 73.5 with the true
  photo, 7.5 with another one, 13.2 with a zero image, 52.7 with permuted tokens. A better find model is not a
  model that guesses better without the photo; all of its gain needs the image.

### 7.2 Flip test (val)

The photo is mirrored and "left" / "right" are swapped in the phrase; the answer is consistent if the mirrored
first box and the second box have IoU ≥ 0.5. Then only the photo is mirrored.

| run                             | phrases                   |   Acc plain |   Acc mirrored, words swapped |   Acc mirrored, photo only | consistent, %     |
|:--------------------------------|:--------------------------|------------:|------------------------------:|---------------------------:|:------------------|
| ours, three tasks               | with left/right (5103)    |        70.8 |                          71.1 |                        2.7 | 80.5              |
| ours, three tasks               | without left/right (5731) |        60.2 |                          60.5 |                       60.5 | 66.7              |
| ours, three tasks               | all                       |             |                               |                            | 73.2 [71.8, 74.5] |
| ready model, three tasks        | with left/right (5103)    |        83.8 |                          83.2 |                        7.8 | 89.5              |
| ready model, three tasks        | without left/right (5731) |        79.5 |                          78.4 |                       78.4 | 83.0              |
| ready model, three tasks        | all                       |             |                               |                            | 86.0 [84.9, 87.1] |
| baseline alignment, three tasks | with left/right (5103)    |        71.3 |                          70.1 |                        2.4 | 82.8              |
| baseline alignment, three tasks | without left/right (5731) |        59.7 |                          59.2 |                       59.2 | 66.3              |
| baseline alignment, three tasks | all                       |             |                               |                            | 74.1 [72.7, 75.4] |
| ours, find only, LoRA lr 1e-3   | with left/right (5103)    |        77   |                          78.3 |                        4.5 | 85.2              |
| ours, find only, LoRA lr 1e-3   | without left/right (5731) |        70.3 |                          69   |                       69   | 76.5              |
| ours, find only, LoRA lr 1e-3   | all                       |             |                               |                            | 80.6 [79.4, 81.7] |

- **Consistency** is 73.2% [71.8, 74.5] for our three-task model, 80.6% [79.4, 81.7] for the find-only model and
  86.0% [84.9, 87.1] for the ready model: it follows the accuracy. Accuracy on the mirrored pair is the same as on
  the original (65.5 against 65.2 for ours), so the model has no left-right bias.
- **Mirroring only the photo** is the control: on the 5,103 phrases with "left" or "right" the accuracy against
  the mirrored box falls from 70.8 to 2.7 (the model follows the word to the other side, as it should), and on
  the 5,731 other phrases it does not move (60.2 → 60.5). The model reads the spatial words and binds them to
  the image frame.

## 8. Test results (testA and testB, evaluated once)

Every model below was evaluated on the test splits once, after the choices above had been made on val; no choice
was made from a test number.
Acc@0.5 with the 95% interval from a bootstrap over the 750 images of each split, and the binomial interval:

| Model | testA (people), 5,657 phrases | binomial | testB (other objects), 5,095 phrases | binomial |
|---|---|---|---|---|
| Constant box | 11.4 [10.0, 12.7] | [10.6, 12.2] | 10.1 [8.7, 11.5] | [9.3, 10.9] |
| Ours, three tasks | **71.6** [69.7, 73.3] | [70.4, 72.7] | **58.9** [56.6, 61.1] | [57.5, 60.2] |
| Ready model, three tasks | **85.4** [83.8, 86.8] | [84.5, 86.3] | **76.4** [74.3, 78.5] | [75.2, 77.6] |
| Baseline alignment, three tasks | 70.9 [69.0, 72.7] | [69.7, 72.1] | 60.5 [58.2, 62.9] | [59.2, 61.9] |
| Ours, find only, LoRA lr 1e-3 | 78.0 [76.3, 79.7] | [76.9, 79.1] | 67.7 [65.5, 69.9] | [66.4, 69.0] |
| Ours, three tasks, LoRA lr 1e-3 | 66.6 [64.7, 68.6] | [65.4, 67.9] | 53.7 [51.3, 56.0] | [52.3, 55.0] |
| Ours, three tasks + GRPO (section 10) | 73.9 [72.1, 75.8] | [72.8, 75.1] | 63.4 [61.1, 65.7] | [62.1, 64.8] |
| Ours, find only + GRPO (section 10) | 79.5 [77.9, 81.1] | [78.5, 80.6] | 69.5 [67.3, 71.7] | [68.2, 70.7] |

| Model | mean IoU A / B | describe: listener Acc@0.5 A / B | describe BLEU-4 A / B | scene BLEU-4 A / B | scene CIDEr A / B |
|---|---|---|---|---|---|
| Ours, three tasks | 0.597 / 0.522 | 71.1 / 59.6 | 15.0 / 16.7 | 35.6 / 31.1 | 0.994 / 1.138 |
| Ready model, three tasks | 0.716 / 0.641 | 72.5 / 60.9 | 16.6 / 19.8 | 39.2 / 35.1 | 1.124 / 1.299 |
| Baseline alignment, three tasks | 0.596 / 0.528 | 70.3 / 60.0 | 13.1 / 18.7 | 35.7 / 30.7 | 0.987 / 1.126 |

Paired comparisons on the same phrases (McNemar's exact test, and the difference with its interval from a bootstrap
over images; `results/tables/test_pairs.json`, `find_only_pairs.json`, `grpo_test_pairs.json`):

| Comparison (first vs second) | Split | Difference, points | Only the first right | Only the second right | p |
|---|---|---|---|---|---|
| Ready model vs ours, three tasks | testA | +13.9 [12.4, 15.3] | 984 | 200 | 1e-124 |
| Ready model vs ours, three tasks | testB | +17.5 [15.6, 19.5] | 1,152 | 259 | 2e-134 |
| Ready model vs ours, find only (lr 1e-3) | testA | +7.4 [6.0, 8.7] | 677 | 259 | 9e-44 |
| Ready model vs ours, find only (lr 1e-3) | testB | +8.7 [7.0, 10.5] | 802 | 357 | 8e-40 |
| Ready model vs ours, find only + GRPO | testA | +5.9 [4.6, 7.2] | 614 | 280 | 2e-29 |
| Ready model vs ours, find only + GRPO | testB | +6.9 [5.2, 8.6] | 738 | 385 | 3e-26 |
| Find only vs three tasks, both at lr 1e-3 | testA | +11.4 [9.9, 12.9] | 900 | 255 | 1e-84 |
| Find only vs three tasks, both at lr 1e-3 | testB | +14.0 [12.3, 15.6] | 964 | 250 | 3e-99 |
| Find only (lr 1e-3) vs three tasks (recipe, lr 3e-3) | testA | +6.5 [5.2, 7.8] | 672 | 306 | 3e-32 |
| Find only (lr 1e-3) vs three tasks (recipe, lr 3e-3) | testB | +8.8 [7.2, 10.3] | 757 | 309 | 6e-44 |
| Ours vs baseline alignment, three tasks | testA | +0.7 [−0.5, 1.9] | 466 | 427 | 0.20 |
| Ours vs baseline alignment, three tasks | testB | −1.6 [−3.1, −0.1] | 429 | 512 | 0.0075 |

- **Our best model against the ready model.** The ready model is 13.9 points ahead of our three-task model on
  testA and 17.5 on testB, 7.4 and 8.7 points ahead of our find-only model (lr 1e-3), and 5.9 and 6.9 points ahead
  of our best find model (find only + GRPO); every difference is far outside its interval.
- **Three tasks against find only.** At the same learning rate (1e-3) find only is 11.4 and 14.0 points ahead; the
  val result (13.6) holds on both test splits. Against the three-task model of the recipe it is 6.5 and 8.8 ahead.
- People (testA) are easier than other objects (testB) by 12.7 points for our model and 9.0 for the ready model,
  the same direction as in the val error analysis.
- Our version and the baseline alignment are not distinguishable on testA; on testB the baseline is 1.6 points
  ahead (p = 0.0075). Together with the tie on val (65.2 and 65.2) this says that the alignment regime has no
  reliable effect on finding after the full fine-tuning.
- The intervals from the bootstrap over images are 1.5-1.8 times wider than the binomial ones on the test splits.
- The listener metric for describing is close to the listener's own accuracy on human phrases in every split
  (71.6 and 58.9), for every speaker: it is capped by the listener (section 6.4).

## 9. Error analysis on val: where does our model lose to the ready one?

| slice                 | group          |   phrases |   ours, three tasks |   ready model, three tasks |   baseline alignment, three tasks |   ours, find only, LoRA lr 1e-3 |   ours, three tasks + GRPO, lr 1e-4 |
|:----------------------|:---------------|----------:|--------------------:|---------------------------:|----------------------------------:|--------------------------------:|------------------------------------:|
| box area              | large (>20%)   |      3982 |                80.3 |                       90.3 |                              80   |                            85.1 |                                85   |
| box area              | medium (5-20%) |      6630 |                57.3 |                       77.2 |                              57.4 |                            67.5 |                                61.4 |
| box area              | small (<5%)    |       222 |                30.6 |                       53.6 |                              29.3 |                            44.1 |                                26.1 |
| category              | other          |      5336 |                57.3 |                       76.6 |                              57.9 |                            67.1 |                                61.3 |
| category              | person         |      5498 |                72.9 |                       86.3 |                              72.2 |                            79.7 |                                77.1 |
| spatial words         | with           |      7096 |                65.5 |                       80.3 |                              65.3 |                            72.9 |                                69.3 |
| spatial words         | without        |      3738 |                64.7 |                       83.8 |                              64.8 |                            74.6 |                                69.3 |
| same category objects | 2              |      3742 |                73.5 |                       87.5 |                              73.5 |                            81.1 |                                76.9 |
| same category objects | 3-4            |      2865 |                67.8 |                       84.7 |                              68   |                            75   |                                72   |
| same category objects | 5+             |      4227 |                56.1 |                       74.1 |                              55.8 |                            65.7 |                                60.8 |

- **Box size is the main axis.** Our model finds 80% of the large objects and 31% of the small ones; the ready model
  loses much less on the way down (90 → 54). The gap between the models grows from 10 points on large boxes to 20
  on medium and 23 on small ones.
- **Precision of the box.** Acc@0.75 is 27.3% for our model and 53.0% for the ready model: among the answers that
  count as hits at 0.5, 42% of ours and 65% of the ready model's also pass 0.75. Of our 3,769 misses 46% have
  IoU ≥ 0.3 (the right region, a loose box), 28% have IoU 0.1-0.3 and 26% are in the wrong place (IoU < 0.1). Our
  frozen encoder was trained for image-text matching; in the ready model it was trained further together with the
  LM on tasks that need fine localisation (documents, charts, grounding).
- **People are easier than other objects** for both models (72.9 against 57.3 for ours), and the ready model gains
  more on the other objects (+19.3) than on people (+13.4).
- **Spatial words.** Phrases with "left" or "right" are 10.6 points easier for our model than the rest (70.8
  against 60.2): position is what 64 tokens carry best. With the broader list of spatial words the difference is
  small (65.5 against 64.7). The ready model is the other way round, better on phrases without spatial words
  (83.8 against 80.3): it resolves "the lady with the blue shirt" by appearance, where our model is weakest. Its
  advantage is 19.1 points on phrases without spatial words and 14.8 on phrases with them.
- **Crowded scenes.** With 2 objects of the category in the photo our model is at 73.5%, with 5 or more at 56.1%;
  the ready model falls from 87.5 to 74.1. Its advantage grows from 14.0 to 18.0 points.
- **Overlap of the errors.** 6,584 phrases are found by both, 2,249 only by the ready model, 481 only by ours,
  1,520 by neither.
- **The better recipe closes about half of the distance on every slice.** The find-only model at LoRA lr 1e-3
  (section 6.4) stands between our three-task model and the ready model everywhere: small boxes 44.1 (30.6 and
  53.6), medium 67.5 (57.3 and 77.2), large 85.1 (80.3 and 90.3), objects other than people 67.1 (57.3 and 76.6),
  5 or more objects of the category 65.7 (56.1 and 74.1), Acc@0.75 37.2 (27.3 and 53.0). The order of difficulty
  does not change; what the ready model keeps is the same list as above: small objects, tight boxes, appearance.

![Predicted boxes](results/figures/examples.jpg)

## 10. GRPO with an IoU reward (optional part)

`src/ownvlm/grpo.py`, `scripts/grpo.py`, `configs/grpo.yaml`; hypotheses in `HYPOTHESES.md`, block 5.

**Setup.** The start is our three-task model. One step takes 32 train phrases. For each phrase the current model
samples 8 answers at temperature 1 (no gradients); every answer goes through the parser of 6.2 and gets the reward
r = IoU with the true box, or 0 if it has no four numbers. Inside a group the advantage is
A = (r − mean) / (std + 1e-6); a group whose 8 rewards are equal says nothing about which answer is better and is
skipped. The loss is −(1/N) Σ A · log p(answer | image, phrase), with the log-probability of the whole answer (the
sum over its 21 tokens) recomputed with gradients. The samples come from the current weights and are used for one
update, so there is no importance ratio, clipping or KL term: it is the policy gradient with the group baseline and
normalisation of GRPO. Only a fresh LoRA (r = 16, 3.28M parameters) is trained, on top of the merged supervised
one; connector and encoder are frozen. AdamW with a constant learning rate, gradient clipping at 1.0. 400 steps are
12,800 phrases (11% of the train phrases, all of them already seen in the supervised stage) and 102,400 sampled
answers.

**Result on val (10,834 phrases; the learning rate is chosen here).**

| model                                           |   Acc@0.5 |   mean IoU |   unparsed, % |   extra text, % |   median area ratio |   whole-image boxes, % |   IoU 0.3-0.5, % |   IoU 0.5-0.6, % | right only after / only before   |   McNemar p |   GPU-min |
|:------------------------------------------------|----------:|-----------:|--------------:|----------------:|--------------------:|-----------------------:|-----------------:|-----------------:|:---------------------------------|------------:|----------:|
| before GRPO                                     |      65.2 |      0.557 |             0 |            0    |               1.006 |                   1.32 |             16   |             12.6 |                                  |             |           |
| ours, three tasks + GRPO, lr 1e-4               |      69.3 |      0.584 |             0 |            0.03 |               1.104 |                   0.42 |             15.2 |             13   | 879 / 434                        |     3.6e-35 |      11.8 |
| ours, three tasks + GRPO, lr 3e-4               |      68.9 |      0.585 |             0 |            0.02 |               1.103 |                   0.51 |             15.8 |             12.4 | 918 / 521                        |     8.1e-26 |      18   |
| supervised control: the same 400 steps, lr 1e-4 |      65.8 |      0.561 |             0 |            0    |               1.006 |                   1.18 |             15.7 |             12.4 | 238 / 172                        |     0.0013  |       2.1 |

![GRPO](results/figures/grpo.png)

- **Acc@0.5 rises from 65.2 to 69.3** (+4.1 points, interval of the paired difference over images [3.4, 4.9]; 879
  phrases become right, 434 become wrong, McNemar p = 4e-35). Mean IoU rises with it (0.557 → 0.584), and so does
  the accuracy at every threshold: Acc@0.3 81.2 → 84.5, Acc@0.75 27.3 → 29.7, Acc@0.9 5.2 → 5.6. The reward is a
  continuous IoU, so there is no threshold to game, and the numbers agree.
- **Most of the gain comes in the first 100 steps** (3,200 phrases): 65.1 → 69.2 on the 1,500-phrase val subset,
  then 68.4-70.1 without a trend; the standard error of that subset is 1.2 points. The two learning rates are not
  distinguishable (69.3 against 68.9, paired difference 0.4 [−0.1, 1.0], p = 0.07); lr 1e-4 has the higher val
  accuracy and is the GRPO model reported on the test splits.
- **Near misses are what gets fixed.** Of the 879 phrases gained, 684 (78%) had IoU 0.3-0.5 before; only 66 came
  from boxes in the wrong place (IoU < 0.1). GRPO does not teach the model to pick another object, it adjusts the
  extent of a box that was already on the right one.
- **Reward hack (a), inflated boxes: present, and it has a price.** The median ratio of the predicted to the true
  box area moves from 1.006 to 1.104, and the share of boxes larger than the true one from 51% to 63%. This is
  what an IoU reward asks for when the position is uncertain: with a shift of 10% of the side, a box of the true
  size has IoU 0.82 and a box 20% wider has 0.83, and the larger box loses less as the shift grows. The samples at
  temperature 1 have a median ratio of 1.10 from the first step to the last; the greedy answer moved to where the
  samples earn most. It is not the degenerate hack: whole-image boxes fall from 1.3% to 0.4%. The price is paid by
  small objects, where a larger box costs most: Acc@0.5 on boxes under 5% of the image falls from 30.6 to 26.1
  (222 phrases), while medium boxes gain 4.1 points and large ones 4.7.
- **Reward hack (b), format: absent.** The reward has no term for a valid answer, and none was needed: 0 unparsed
  greedy answers before and after, 3 of 10,834 answers with extra text after GRPO (0 before), at most 0.1%
  unparsed samples during the training.
- **Empty groups are rare.** 1.3% of the groups are skipped in the first 100 steps and 2.0% in the last 100: with
  12 sampled digits per box, 8 samples are almost always 8 different boxes (7.99 distinct answers per group on
  average). The policy sharpens a little: the mean reward of the samples rises from 0.57 to 0.61 while the best of
  the 8 falls from 0.71 to 0.69.
- **The gain belongs to the reward, not to the extra steps.** The supervised stage ended with its learning rate at
  zero, so a part of any further gain could be just more training. The control trains the same start for the same
  400 steps of 32 phrases, in the same order, with the supervised loss (a fresh LoRA at lr 1e-4, connector frozen):
  val Acc@0.5 65.2 → 65.8 (+0.6 points [0.2, 1.0], McNemar p = 0.001), median area ratio 1.006. GRPO is 3.5 points
  above the control on the same phrases ([2.8, 4.3], p = 8e-27), and the larger boxes appear only with the reward.

**Test splits (evaluated once, for the lr 1e-4 model).**

| Model | testA Acc@0.5 | testB Acc@0.5 |
|---|---|---|
| Ours, three tasks | 71.6 [69.7, 73.3] | 58.9 [56.6, 61.1] |
| Ours, three tasks + GRPO | **73.9** [72.1, 75.8] | **63.4** [61.1, 65.7] |
| Paired difference, interval over images | +2.4 [1.4, 3.4] | +4.5 [3.3, 5.8] |
| Right only after / only before, McNemar p | 365 / 230, p = 3e-8 | 459 / 227, p = 5e-19 |
| Ready model, three tasks | 85.4 [83.8, 86.8] | 76.4 [74.3, 78.5] |

The gain holds on both test splits and is larger on testB (objects other than people). It closes about a quarter of
the distance to the ready model (val: 65.2 → 69.3 against 81.5) and does not change the conclusion of section 9:
what separates the two models is which object and how tight a box, and GRPO moves only the second a little.

**The same GRPO from our best find model** (find only at LoRA lr 1e-3, 73.5 on val; `HYPOTHESES.md`, block 5c; the
learning rate 1e-4 chosen above, nothing else changed):

| model                           |   Acc@0.5 |   mean IoU |   unparsed, % |   extra text, % |   median area ratio |   whole-image boxes, % |   IoU 0.3-0.5, % |   IoU 0.5-0.6, % | right only after / only before   |   McNemar p |   GPU-min |
|:--------------------------------|----------:|-----------:|--------------:|----------------:|--------------------:|-----------------------:|-----------------:|-----------------:|:---------------------------------|------------:|----------:|
| before GRPO                     |      73.5 |      0.614 |          0    |            0    |               1.012 |                   0.82 |             12   |             10.4 |                                  |             |           |
| ours, find only + GRPO, lr 1e-4 |      74.3 |      0.624 |          0.04 |            0.24 |               1.049 |                   0.36 |             12.5 |             10.1 | 439 / 347                        |      0.0012 |      17.2 |

| | val | testA | testB |
|---|---|---|---|
| Find only | 73.5 [72.0, 74.9] | 78.0 [76.3, 79.7] | 67.7 [65.5, 69.9] |
| Find only + GRPO | **74.3** [72.9, 75.7] | **79.5** [77.9, 81.1] | **69.5** [67.3, 71.7] |
| Paired difference, interval over images | +0.9 [0.2, 1.5] | +1.5 [0.8, 2.1] | +1.8 [0.9, 2.8] |
| Right only after / only before, McNemar p | 439 / 347, p = 0.001 | 195 / 111, p = 2e-6 | 248 / 156, p = 5e-6 |

- **The gain is about five times smaller on val** (0.9 against 4.1 points). A model that spent its whole budget on
  boxes leaves the reward less to correct: before GRPO 12.0% of its answers are near misses with IoU 0.3-0.5,
  against 16.0% for the three-task model. On the 1,500-phrase val subset the curve has no trend at all (73.0 at
  the start, 73.6 at the end); the gain is visible only in the paired tests on the full splits.
- **The side effects repeat.** The boxes grow (median area ratio 1.012 → 1.049), whole-image boxes become rarer
  (0.8% → 0.4%), and small objects pay again, more than before: 44.1 → 34.2 on the 222 phrases with boxes under 5%
  of the image, while medium and large boxes gain 1.0 and 1.2 points.
- **This time the format moves a little.** After GRPO 4 of the 10,834 answers have no four numbers, 26 have extra
  text and 10 have swapped corners (0, 0 and 1 before). The reward punishes an unparseable answer with 0 but has
  nothing against text after a valid box; from this start a few samples found that out.
- **This is our best model for finding:** 74.3 on val, 79.5 and 69.5 on the test splits. The ready model stays
  7.2, 5.9 and 6.9 points ahead (McNemar p < 1e-25 on each split).

## 11. Conclusions

### 11.1 Which choice in Part 2 mattered for the fine-tuning, and which did not? Was the best captioner the best start?

- **After the full fine-tuning nothing from Part 2 is left in the find accuracy.** Our version and the baseline
  alignment end at 65.2 and 65.2 on val (p = 0.91), 71.6 and 70.9 on testA (p = 0.20), 58.9 and 60.5 on testB
  (p = 0.008, the baseline ahead). The fine-tuning trains a LoRA over the whole LM on 326,000 examples; what a
  LoRA at the image positions learned from 290,000 captions is relearned on the way. The only trace is in
  describing objects, where the baseline's phrases are found 1.6-1.8 points more often (6.4).
- **At a small fine-tuning budget the same choice decided the result.** In the 96,000-example find-only probe the
  start sets how fast the model learns to write coordinates: the connector-only start gives 39.8 and 25.9 in two
  seeds, our version 60.0 and 53.2. Two seeds of one probe differ by 7-14 points, so only this kind of difference
  can be read from the probes; the order among our version, plain LoRA (51.7), the MLP connector (54.7) and 256
  tokens (58.1) is not established.
- **The best captioner was not the best start.** Plain LoRA has the best caption loss of the 64-token versions
  (2.057) and is no better a start than our version (2.126); the MLP connector, with the baseline's caption loss,
  is 15-29 points above the baseline's two seeds. The gaps explain why a caption metric cannot rank the starts: a
  caption does not need the layout of the image tokens (permuting them costs 0.01 nats), a box does (permuting
  them costs 18-21 points). Caption loss measures what the LM can say about a bag of image tokens; finding needs
  to know where they are.
- **What mattered more than any choice of Part 2 was the fine-tuning recipe.** Our best find model differs from
  our three-task model in nothing that was chosen in Part 2, only in what the 326,000 examples were spent on: find
  only at LoRA lr 1e-3 gives 73.5, three tasks 59.9 at the same rate and 65.2 at the recipe's rate (6.4). And the
  recipe's rate, right for three tasks, destroys the find-only run.

### 11.2 What does the training data of the ready model give that our connector cannot replace?

The two models have the same encoder, the same LM and the same connector type; after the same fine-tuning the ready
model is 16.3 points ahead on val (13.9 on testA, 17.5 on testB), and still 7.2 points ahead of our best find
model (find only + GRPO). The error analysis says what the difference consists of:

- **Fine localisation.** Acc@0.75 is 53.0% against 27.3%; small boxes 53.6% against 30.6%. Our encoder is frozen
  SigLIP 2, trained to match whole images with texts; in the ready model it was trained further together with the
  LM on tasks that need exact positions. A connector can only pass on what the frozen features contain.
- **Position inside the tokens.** With permuted image tokens the ready model loses 9 points and ours 18: its
  tokens carry "where" themselves, ours rely more on the order in the sequence.
- **Appearance, not only position.** The advantage is largest on phrases without spatial words (+19.1 against
  +14.8) and in crowded scenes (+18.0 with 5 or more objects of the category): choosing the right object by
  attributes is what an LM learns from 24M image-text samples and not from 145,000 captions.
- **An LM that already reads image tokens.** Our LM meets image tokens for the first time in the alignment; the
  ready model's LM has read them in 24M samples. Its find loss on val is below ours from the first evaluation of
  the fine-tuning (1.02 against 1.10 at step 500) to the last (0.875 against 0.942).

None of this is in a 12M-parameter projection. In the screening every connector variant moved the caption loss by
at most 0.06 nats, and after the fine-tuning the difference between alignments was zero. Two cautions: a part of
the ready model's advantage is earlier exposure to the COCO photos and to the grounding task family (5.3), so it
is an upper reference rather than a like-for-like competitor; and the data did not give it the task itself
(zero-shot it is at 3.9% in its own box format): it gave a model that learns the task better.

### 11.3 When is it worth building your own small VLM instead of fine-tuning a ready one?

For accuracy on a downstream task with the same fine-tuning data, it is not: with the same recipe and the same
GPU-minutes the ready model is 16 points ahead on finding and ahead on both describing tasks, it is still 7 points
ahead of our best find-only model, and it does not need the alignment stage at all. Building one's own is worth it
when something other than that number matters:

- **Control over what the model has seen.** Nothing we trained saw a COCO photo before the fine-tuning or a test
  photo at any time (what the two pretrained parts met in their own pretraining is outside our control); the
  ready model has seen COCO in many subsets and the grounding prompts. For a clean measurement, or when the
  licence or the origin of the training data matters, this decides.
- **Guarantees about the LM.** Our alignment leaves the text behaviour of SmolLM2 exactly unchanged (text KL 0,
  100% top-1 agreement); the ready model's LM has moved (0.28), and a plainly LoRA-trained one turned into a
  captioner (1.11). When one LM has to serve text and images, the image-position adapters keep it intact.
- **A pair of parts for which no ready VLM exists:** another language, a domain encoder, a smaller or newer LM.
  The alignment costs 25-29 GPU-minutes; that is cheap, and a connector-only alignment already gave a usable
  start (the baseline alignment reached the same find accuracy as ours).
- **A narrow output style that matches one's own data.** On Flickr30k captions our model, trained on 145,000
  in-domain captions, has BLEU-4 32.0 against 15.2 for the ready model out of the box. The advantage is the style,
  and it disappears once the ready model is fine-tuned on short captions too (27.1 after COCO captions).
- **Understanding.** Every measurement in this report that says where the image is used (the gaps, the
  permutation, the image-position adapters, the collapse at a high learning rate) was possible because every part
  was ours to change.

### 11.4 Hypotheses that turned out wrong

The full log with the reasons is `HYPOTHESES.md`; the wrong predictions that taught the most:

| Hypothesis | Predicted | Measured | What it showed |
|---|---|---|---|
| H1.6 permuted image tokens, captions | gap 0.1-0.4 nats | 0.01 | for captions the LM reads the image tokens as a bag |
| H4.2 permuted image tokens, boxes | falls to the zero-image level (about 13%) | 47.1% | position travels mostly inside the tokens, only partly in their order |
| H4.1 zero image | 15-25% from the phrase alone | 12.6%, 43% of answers are the whole image | zeros are an input the model never saw; it falls back to a default, which makes zeros a weak test |
| H2.4 the ready model looks more | gap(another image) 1.5 times ours | smaller than ours (1.33 against 1.59) | caption gaps do not compare models with different caption styles |
| H1.2 full fine-tuning drifts most | text KL 3 times LoRA's | lower than LoRA's (0.43 against 0.83) | the drift follows the learning rate, not the number of trained weights |
| H1.7 our version would be MLP + LoRA | MLP + LoRA wins the screening | the MLP adds nothing, plain LoRA breaks the text-KL limit | led to LoRA at the image positions (block 1b) |
| H3.1 digits beat location tokens | by 3-10 points | level at lr 1e-3, but 13.5% of location answers incomplete | the formats differ in failure modes, not in accuracy |
| H3.2 levels | ours 35-50%, ready 55-70% | 65.2% and 81.5% | as in H1.7 and H2.3, every predicted level was too low: a frozen 360M LM reads 64 projected SigLIP tokens much better than assumed |
| H3.4 the alignment regime washes out | under 3 points in the probe too | 20 points in the 96k probe, 0 at the full budget | the alignment sets the speed of the fine-tuning, not its end point |
| H3.3 find only against three tasks | find only 2-5 points ahead | collapse at the recipe's learning rate; +13.6 points at lr 1e-3 | the other tasks do not help finding, they take two thirds of the budget; and whether a learning rate is stable depends on the task mix |
| H5.1, H5.3 GRPO | +1 to +3 points, boxes 2-8% larger | +4.1 points from the three-task model (+0.9 from the find-only one), boxes 10% larger, small objects worse | the IoU reward buys accuracy partly with larger boxes, and gives the most where supervised training gave the least |

Not predicted at all: the collapses at LoRA lr 3e-3 (6.4), and that plain LoRA on captions makes the LM answer
text questions with captions (4.4).

## Reproducing

```bash
uv sync --frozen
uv run pytest -q                                  # boxes, parser, metrics, connectors, LoRA, Appendix 2 exercises
uv run python scripts/prepare_data.py             # Flickr30k and the RefCOCO photos as 512 x 512 arrays, about 40 GB in data/
uv run python scripts/blind_baselines.py --splits val testA testB
```

Every run saves its fully resolved config next to its results, and that file reproduces the run (a run that starts
from another one needs the checkpoint of its parent in `checkpoints/`):

```bash
uv run python scripts/train.py --config results/align_base/config.yaml
uv run python scripts/train.py --config results/align_mine/config.yaml
uv run python scripts/evaluate.py --run align_mine --suite flickr --split val --parts loss captions kl --beams 1 3
uv run python scripts/train.py --config results/ft_mine/config.yaml
uv run python scripts/evaluate.py --run ft_mine --suite ground --split val --parts find gaps flip scene describe
uv run python scripts/evaluate.py --run ft_mine --suite ground --split val --parts listen --listener ft_mine
uv run python scripts/grpo.py --config results/grpo_lr1e-4/config.yaml
uv run python scripts/compare.py --pairs ft_ready:ft_mine grpo_lr1e-4:ft_mine --files refcoco_val_find
uv run python scripts/report.py                   # results/tables, results/figures
```

`notebooks/assignment3.ipynb` is executed and keeps its outputs: it walks through all results from `results/`
on CPU (tables, intervals, McNemar tests, tensor shapes and parameter counts, box formats, the unit tests and the
exercises). Re-run it with `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/assignment3.ipynb`.

`scripts/evaluate.py` writes one JSON with the metrics and one JSONL with the per-example predictions for every
evaluation (`results/<run>/<name>.json` and `.jsonl`). `remote/queue_*.txt` list all jobs in the order they were
run. `configs/debug/` holds a tiny CPU configuration (SmolLM2-135M, a few dozen examples) that goes through every
code path in a few minutes.

| Path | What |
|---|---|
| `notebooks/assignment3.ipynb` | executed walkthrough of all results for the defence (CPU, no checkpoints needed) |
| `src/ownvlm/model.py` | the VLM: image tokens, sequence building, loss on the answer tokens, generation, location tokens |
| `src/ownvlm/connectors.py` | pixel shuffle + linear / MLP, average pooling + MLP, resampler |
| `src/ownvlm/lora.py` | LoRA, LoRA at the image positions, merging |
| `src/ownvlm/nanovlm.py` | the ready model inside the same `VLM` class |
| `src/ownvlm/runs.py` | building a model from the chain of runs it comes from; checkpoints hold the trained parts only |
| `src/ownvlm/train.py`, `src/ownvlm/grpo.py` | supervised training with resume; GRPO |
| `src/ownvlm/boxes.py`, `src/ownvlm/metrics.py` | box formats, parser, IoU, flips; Acc@0.5, intervals, McNemar, BLEU-4, CIDEr |
| `src/ownvlm/data.py`, `src/ownvlm/evaluate.py` | tasks and prompts; losses, gaps, generation, flip test, listener, error slices, text KL |
| `scripts/` | data preparation, training, evaluation, blind baselines, paired tests, report, figures |
| `remote/` | job runner for rented GPU machines and the job queues |
| `HYPOTHESES.md` | predictions written before each block of runs, outcomes after |

## Compute

All runs were made on single RTX 4090 machines rented on Vast.ai and driven by `remote/runner.sh`: a machine reads a
queue of jobs, skips the finished ones, resumes an interrupted training from its last checkpoint (saved every 250
steps) and publishes metrics, predictions and the small checkpoints after every job, so losing a machine costs at
most one job.

| Machine | Kind | $/h | GPU hours | Cost, $ | What ran |
|---|---|---|---|---|---|
| 1 | on-demand | 0.41 | 5.9 | 2.82 | screening, our three-task fine-tuning, test evaluations, GRPO (lr 3e-4 and from the find-only model), the lr 1e-3 pair, seed repeats |
| 2 | on-demand | 0.43 | 5.2 | 2.41 | screening, probes, fine-tuning of the ready model, GRPO (lr 1e-4), the stopped second find-only seed |
| 3 | on-demand | 0.40 | 4.0 | 1.86 | connector learning rates, screening, the three full alignments, baseline-alignment fine-tuning |
| 4 | on-demand | 0.41 | 2.5 | 1.27 | probes, the collapsed find-only run |
| 5 | on-demand | 0.44 | 2.0 | 0.95 | LoRA learning rates, probes |
| 6 | interruptible | 0.25 | 0.3 | 0.13 | data preparation; preempted |
| 7 | interruptible | 0.25 | 0.2 | 0.13 | data preparation, port check, ready model on Flickr30k val; preempted |
| 8 | interruptible | 0.32 | 0.3 | 0.12 | data preparation, ready model on Flickr30k; preempted |
| others | | | | 0.10 | four machines that were preempted or unreachable before their first job |
| **Total** | | | **20.4** | **9.80** | GPU 8.38, disk 1.03, traffic 0.38 |

57 training runs took 11.6 GPU-hours of training time; 20.4 GPU-hours were billed. The rest is evaluation (every
find evaluation generates 10,834 boxes, and the gaps and the flip test repeat it five more times), the data
preparation on every new machine (15-20 minutes each), set-up, and the idle minutes before a machine with an empty
queue stops itself. The first machines were interruptible (about $0.25 per hour); all three were preempted within
half an hour, so the rest of the work ran on on-demand machines ($0.40-0.44 per hour). Disk is billed while a
machine is stopped too. One full alignment costs about $0.20, one full fine-tuning with its evaluations about $0.35.

