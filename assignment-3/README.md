# AI401 Assignment 3: a small VLM from a frozen SigLIP 2 and SmolLM2, taught to find and describe objects

A text-only language model (SmolLM2-360M-Instruct) gets a frozen image encoder (SigLIP 2 B/16 at 512 px) through a
connector that is trained from scratch on Flickr30k captions. The result is compared with a ready model of exactly
the same architecture trained on far more data (nanoVLM-460M-8k), and both are fine-tuned with one recipe on three
tasks over the RefCOCO photos: find an object by a phrase, describe an object in a box, describe the scene.

SUMMARY_PLACEHOLDER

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

**Describe the object.** The generated phrase is given to a find model (the listener: our best find model, fixed for
all comparisons), and the phrase counts as correct if the listener's box has IoU ≥ 0.5 with the box that was
described. BLEU-4 against the 2-3 reference phrases of the object is reported too; it is low for every model because
many different phrases single out the same object.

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

BLIND_PLACEHOLDER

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

MODEL_PLACEHOLDER
