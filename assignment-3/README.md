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

SCREENING_TABLE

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

ALIGN_VAL_TABLE

![Alignment curves](results/figures/alignment.png)

Both versions saw the same 290,000 pairs. GPU-minutes on one RTX 4090: 24.8 for the baseline and 28.7 for ours
(+16%: the extra forward and backward through the low-rank matrices). Beam search with 3 beams adds 1.2-1.5 BLEU-4
on val for both and is the decoding used for the test numbers; greedy numbers are kept in the tables.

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

READY_TEST_TABLE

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
the opposite sign to what one expects (BLEU-4 31.0 against 15.2 with 3 beams, in favour of the baseline), because the benchmark
rewards the caption style of its own training set. The honest measurement of what the data gives is section 6:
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
| Location tokens, 4 tokens | 33.5 | 13.5% | 20.5 | 0.0% |

At lr 1e-3 the two formats are level (McNemar p = 0.21), but 13.5% of the location-token answers are incomplete:
the model writes a digit where a location token should be, for example `<loc236><loc608>4<loc999>`. At the
learning rate that is best for digits, location tokens fall to 20.5%. A digit is one of 10 classes that the LM
already knows and sees 12 times per box; each of the 1,000 new tokens is the target about 480 times in the whole
probe and has to be learned from scratch, with neighbouring cells sharing nothing. **Digits are used everywhere
below.** The price is speed: 21 decoding steps per box instead of 5.

### 6.3 Recipe, chosen on val

Connector + LoRA (r = 16, α = 32, q/k/v/o of all 32 layers, plain LoRA at every position), encoder frozen, AdamW,
cosine schedule, batch 64, 326,000 examples per run (5,093 steps). The probes below are find-only runs of 96,000
examples from the 80k-pair baseline alignment (`results/ftlr_*`, `results/ftconn_3e-3`, `results/probe_*`):

| Choice | Values tried (val Acc@0.5) | Chosen |
|---|---|---|
| LoRA learning rate | 3e-4: 25.8, 1e-3: 32.9, **3e-3: 39.8**, 1e-2: 8.5 | 3e-3 |
| Connector learning rate | **3e-4: 39.8**, 3e-3: 35.8 | 3e-4 |
| Box format | digits 39.8, location tokens 20.5 (at lr 3e-3) | digits |
| Flip augmentation with swapped words, p = 0.5 | off 32.9, on 32.8 (lr 1e-3, McNemar p = 0.72) | off |

The same recipe is used for every run of 6.4, including the ready model.

### 6.4 The runs (val: 1,500 photos, 10,834 phrases, 3,811 objects)

MAIN_VAL_TABLE

- **The ready model is 16.3 points ahead with the same recipe** (81.5 against 65.2 Acc@0.5, McNemar p < 1e-270 on
  the same phrases), and ahead on the two describing tasks too. Section 9 shows where.
- **After the full fine-tuning the alignment regime no longer matters for finding.** Our version and the baseline
  alignment end at 65.2 and 65.2 (939 phrases right only for ours, 933 only for the baseline, p = 0.91), with the
  same val loss curve from the first evaluation on. Fine-tuning trains a LoRA on the whole LM anyway.
- **The parser had nothing to repair.** All 10,834 answers of each fine-tuned model are clean `[ddd, ddd, ddd, ddd]`
  boxes: no extra text, no missing numbers, no swapped corners, no empty boxes. The repair cases appear only in
  runs that went wrong: 13.5% incomplete answers with location tokens (6.2), and extra text in 0.1-1.8% of the
  answers of the collapsed runs below.
- **Intervals.** The bootstrap over images gives intervals 1.74-1.84 times wider than the binomial formula
  (65.2 [63.6, 66.7] against [64.3, 66.1]).

FINDONLY_PARAGRAPH

![Fine-tuning curves](results/figures/finetune.png)

### 6.5 Which choice of the alignment survives the fine-tuning?

The same find-only probe (96,000 examples, the recipe of 6.3) is started from different alignments, all trained on
the same 80,000 caption pairs (`results/tp_*`):

TRANSFER_TABLE

- **The best captioner is not the best start for boxes.** Plain LoRA has the lowest caption loss of the 64-token
  versions (2.057) and gives 51.7; the MLP connector, which changes nothing for captions (2.197 against 2.194),
  gives 54.7 against 39.8 for the linear layer; our version (2.126) gives 60.0, more than 256 tokens (58.1,
  McNemar p = 3e-5). Caption loss does not rank the starts.
- **What helps in our version are the adapters, not the connector.** With the image-position adapters removed
  before the fine-tuning (same connector) the probe gives 40.5, the level of the baseline (39.8, p = 0.09).
- **Alignment as such gives little without the rest.** No alignment at all (random connector) gives 37.6; the
  baseline alignment adds 2.2 points.
- **Geometry.** The resampler start is 7.6 points below the linear connector. Average pooling, which keeps the
  8 × 8 layout but averages each 4 × 4 block instead of concatenating it, gives 49.8 with seed 1, 4.9 points below
  the MLP connector with concatenation; with seed 0 the same probe was hit by a loss spike and ended at 14.9
  (see 6.4 on the instability at this learning rate).
- **But the differences are about speed, not about the end point.** In the full runs of 6.4 (3.4 times more
  examples, three tasks) our version and the baseline end at the same 65.2. The probe measures how quickly a start
  learns to answer with coordinates, and at this learning rate also whether it stays stable.

### 6.6 Forgetting: Flickr30k test before and after the fine-tuning (same prompt, greedy)

FORGETTING_TABLE

- Our version loses 6.1 BLEU-4 points and 0.24 nats after the three-task fine-tuning, the baseline 5.1 and 0.19.
  The captions become shorter (11.4 → 10.1 words): the scene task teaches the plainer COCO style under the same
  prompt. The gap(another image) stays large (1.50), so the model still reads the photo; a part of the "forgetting"
  is a change of style, measured against Flickr references.
- The ready model moves the other way: BLEU-4 14.5 → 27.1, CIDEr 0.24 → 0.71, loss 2.43 → 2.19. It had no short
  caption style before, and COCO captions are much closer to Flickr30k captions than its own long descriptions.
- FINDONLY_FORGETTING

## 7. Does the model look at the image?

### 7.1 Visual gaps on the find task (val Acc@0.5, 95% interval over images)

GAPS_TABLE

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

### 7.2 Flip test (val)

The photo is mirrored and "left" / "right" are swapped in the phrase; the answer is consistent if the mirrored
first box and the second box have IoU ≥ 0.5. Then only the photo is mirrored.

FLIP_TABLE

- **Consistency** is 73.2% [71.8, 74.5] for our model and 86.0% [84.9, 87.1] for the ready model; accuracy on the
  mirrored pair is the same as on the original (65.5 against 65.2 for ours), so the model has no left-right bias.
- **Mirroring only the photo** is the control: on the 5,103 phrases with "left" or "right" the accuracy against
  the mirrored box falls from 70.8 to 2.7 (the model follows the word to the other side, as it should), and on
  the 5,731 other phrases it does not move (60.2 → 60.5). The model reads the spatial words and binds them to
  the image frame.

## 8. Test results (testA and testB, evaluated once)

The final models were evaluated on the test splits once, after every choice above had been made on val.
Acc@0.5 with the 95% interval from a bootstrap over the 750 images of each split, and the binomial interval:

| Model | testA (people), 5,657 phrases | binomial | testB (other objects), 5,095 phrases | binomial |
|---|---|---|---|---|
| Constant box | 11.4 [10.0, 12.7] | [10.6, 12.2] | 10.1 [8.7, 11.5] | [9.3, 10.9] |
| Ours, three tasks | **71.6** [69.7, 73.3] | [70.4, 72.7] | **58.9** [56.6, 61.1] | [57.5, 60.2] |
| Ready model, three tasks | **85.4** [83.8, 86.8] | [84.5, 86.3] | **76.4** [74.3, 78.5] | [75.2, 77.6] |
| Baseline alignment, three tasks | 70.9 [69.0, 72.7] | [69.7, 72.1] | 60.5 [58.2, 62.9] | [59.2, 61.9] |
FINDONLY_TEST_ROWS

| Model | mean IoU A / B | describe: listener Acc@0.5 A / B | describe BLEU-4 A / B | scene BLEU-4 A / B | scene CIDEr A / B |
|---|---|---|---|---|---|
| Ours, three tasks | 0.597 / 0.522 | 71.1 / 59.6 | 15.0 / 16.7 | 35.6 / 31.1 | 0.994 / 1.138 |
| Ready model, three tasks | 0.716 / 0.641 | 72.5 / 60.9 | 16.6 / 19.8 | 39.2 / 35.1 | 1.124 / 1.299 |
| Baseline alignment, three tasks | 0.596 / 0.528 | 70.3 / 60.0 | 13.1 / 18.7 | 35.7 / 30.7 | 0.987 / 1.126 |

Paired comparisons on the same phrases (McNemar's exact test; `results/tables/test_pairs.json`):

| Comparison | Split | Only the first right | Only the second right | p |
|---|---|---|---|---|
| Ready model vs ours | testA | 984 | 200 | 1e-124 |
| Ready model vs ours | testB | 1,152 | 259 | 2e-134 |
| Ours vs baseline alignment | testA | 466 | 427 | 0.20 |
| Ours vs baseline alignment | testB | 429 | 512 | 0.0075 |
FINDONLY_TEST_PAIRS

- The ready model is 13.8 points ahead on testA and 17.5 on testB; the difference is far outside any interval.
- People (testA) are easier than other objects (testB) by 12.7 points for our model and 9.0 for the ready model,
  the same direction as in the val error analysis.
- Our version and the baseline alignment are not distinguishable on testA; on testB the baseline is 1.6 points
  ahead (p = 0.0075). Together with the tie on val (65.2 and 65.2) this says that the alignment regime has no
  reliable effect on finding after the full fine-tuning.
- The intervals from the bootstrap over images are 1.6-1.7 times wider than the binomial ones on the test splits.
- The listener metric for describing is close to the listener's own accuracy on human phrases in every split
  (71.6 and 58.9), for every speaker: it is capped by the listener (section 6.4).

## 9. Error analysis on val: where does our model lose to the ready one?

SLICES_TABLE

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

GRPO_VAL_TABLE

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
  greedy answers before and after, 3 of 10,834 answers with extra text after GRPO (0 before), under 0.1% unparsed
  samples during the training.
- **Empty groups are rare.** 1.3% of the groups are skipped in the first 100 steps and 2.0% in the last 100: with
  12 sampled digits per box, 8 samples are almost always 8 different boxes (7.99 distinct answers per group on
  average). The policy sharpens a little: the mean reward of the samples rises from 0.57 to 0.61 while the best of
  the 8 falls from 0.71 to 0.69.
GRPO_CONTROL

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

CONCLUSIONS_SECTION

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

`scripts/evaluate.py` writes one JSON with the metrics and one JSONL with the per-example predictions for every
evaluation (`results/<run>/<name>.json` and `.jsonl`). `remote/queue_*.txt` list all jobs in the order they were
run. `configs/debug/` holds a tiny CPU configuration (SmolLM2-135M, a few dozen examples) that goes through every
code path in a few minutes.

| Path | What |
|---|---|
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

COMPUTE_TABLE

