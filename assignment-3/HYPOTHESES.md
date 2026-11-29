# Hypotheses log

Each block was written and committed before its experiments were run. The "Outcome" sections were
added after the results (see the git history of this file).

## Block 0: metrics, splits and blind baselines (no model is trained)

What is fixed before any run: boxes are scored in the pixel coordinates of the original photo, a prediction is a hit
at IoU >= 0.5, an answer that cannot be parsed is a miss with IoU 0. Everything is chosen on val (1,500 images,
10,834 phrases); testA and testB are read once at the end. The photo is squashed to 512 x 512, so box coordinates
normalised by width and height are also the coordinates on the encoder grid.

- **H0.1 The best constant box is a large central box.** RefCOCO objects are big (people and things that someone
  bothered to describe), so one box in the middle overlaps many of them. *Prediction:* the box fitted on train covers
  35-55% of the image, gives 8-12% Acc@0.5 on val and a mean IoU of 0.20-0.25. It is better on testA (people only,
  boxes of similar tall shape) than on testB (other objects, more varied shapes) by at least 3 points.
- **H0.2 Phrases of one image are strongly dependent.** One image has 7.2 phrases on average (2.5 objects x 2.8
  phrases), and phrases of the same object succeed or fail together. *Prediction:* for a trained model the 95%
  interval of Acc@0.5 from a bootstrap over images is 1.3-1.7 times wider than the naive binomial interval.
- **H0.3 Half of the phrases are spatial.** RefCOCO was collected in a game with a time limit, so people wrote
  "left guy" instead of describing clothes. *Prediction:* 45-60% of val phrases contain a spatial word, and more
  than 30% contain "left" or "right". This is what makes the flip test (block 4) informative.

### Outcome (block 0)

Numbers: `results/blind/constant_box.json`, `results/blind/split_statistics.json` (computed on CPU from the
annotations only).

- H0.1 **mostly confirmed, the word "central" was wrong.** The best constant box is
  [0.09, 0.16, 0.70, 0.98] in normalised coordinates: it covers 50.0% of the image (predicted 35-55%), gives 11.1%
  Acc@0.5 on train and 10.0% on val (predicted 8-12%) with a mean IoU of 0.229 (predicted 0.20-0.25). But it is not
  central: it starts at the left edge and reaches the bottom. Objects that people refer to stand on the ground, so
  the box goes down to the bottom edge, and a box at one side beats a centred one because a scene with two or three
  similar objects next to each other has no object in the middle. The testA / testB part of the prediction is
  checked with the test splits in block 4.
- H0.2 **confirmed already for the constant box, and stronger than predicted.** The 95% interval of its val Acc@0.5
  is [9.05, 11.04] with the bootstrap over images and [9.46, 10.59] with the binomial formula: 1.76 times wider
  (predicted 1.3-1.7). The trained models are checked in block 4.
- H0.3 **confirmed, slightly above the range.** 65.5% of the val phrases contain a spatial word (predicted 45-60%)
  and 47.1% contain "left" or "right" (predicted more than 30%). A phrase has 3.6 words on average, a val image has
  7.2 phrases, half of the objects are people, and the median object covers 15% of the image.

## Block 1: connector and training regime on Flickr30k (screening, 80k caption pairs per run)

The baseline is the connector of the ready model: pixel shuffle k = 4 (1024 patch tokens -> 64 tokens of
16 x 768 = 12,288 numbers) and one linear layer to the LM width, connector only. Every screening run changes one
thing in it and gets the same 80,000 image-caption pairs (1,250 steps of 64), the same prompt and schedule. The
connector learning rate is chosen for the baseline first (3e-4, 1e-3, 3e-3 on 32k pairs) and the LoRA learning rate
for the LoRA run (1e-4, 3e-4); the choice is by the val caption loss. Reported per run: val loss on the caption
tokens, BLEU-4 and CIDEr of greedy captions, the three visual gaps (loss with another image, with permuted image
tokens, with no image, each minus the loss with the true image), text KL when the LM is trained, GPU-minutes.

- **H1.1 The frozen LM is the bottleneck, not the connector.** A 12,288 -> 960 linear layer already has 11.8M
  parameters; what is missing is an LM that has learned to read 64 foreign vectors in its prompt. *Prediction:*
  LoRA (r = 16 on q, k, v, o of all 32 layers, 3.3M parameters) lowers the val caption loss by 0.15-0.30 nats per
  token against the connector-only baseline; replacing the linear layer by a 2-layer MLP lowers it by less than 0.05.
- **H1.2 Full fine-tuning of the LM is not better than LoRA here and forgets more.** 80k captions are few for
  362M parameters. *Prediction:* val loss within 0.05 of LoRA, text KL at least 3 times larger than with LoRA.
- **H1.3 More image tokens help captions only a little.** Pixel shuffle k = 2 gives 256 tokens of 3,072 numbers.
  A caption needs to know what is in the photo, not where exactly. *Prediction:* val loss improves by 0.03-0.08,
  GPU-minutes grow by 2-2.5 times (the LM reads 4 times more image tokens). Not worth it for captions; whether it
  pays off for boxes is a question for block 3.
- **H1.4 Average pooling loses little on captions.** Pooling 4 x 4 patches keeps the mean feature of the block and
  drops the arrangement inside it; pixel shuffle keeps all 16 vectors. *Prediction:* pooling + MLP is worse than
  pixel shuffle + MLP by 0.02-0.06 nats in caption loss, i.e. a small difference; the difference should be much
  larger for boxes (block 3).
- **H1.5 A query-based connector is the worst at this budget.** A Perceiver resampler (64 learned queries, 2
  cross-attention layers, 14.9M parameters) has to learn from scratch which patch goes to which query, and the
  LM cannot rely on a fixed position of each query on the image grid. *Prediction:* at least 0.10 nats worse than
  the baseline in val loss.
- **H1.6 Order of the visual gaps.** *Prediction for every trained version:* gap(another image) > gap(no image) >
  gap(permuted tokens) > 0. Another image is the strongest because the model is then confidently wrong about the
  content, while with no image it falls back to a generic caption. Expected sizes for the baseline:
  another image 1.0-1.8 nats, no image 0.7-1.4, permuted tokens 0.1-0.4 (captions need the content more than the
  layout). The resampler has the smallest permutation gap, pixel shuffle with 256 tokens the largest.
- **H1.7 Our version.** Before the screening we expect "pixel shuffle k = 4 + MLP + LoRA" to be the version that
  goes on: same 64 tokens and nearly the same GPU-minutes as the baseline, with an LM that can adapt. *Prediction
  for the full budget (290k pairs, 2 epochs):* val loss 0.2-0.3 below the baseline, BLEU-4 on val 3-6 points higher
  (baseline 13-18, ours 18-24), text KL of ours below 0.1 nats per token.

### Outcome (block 1)

Numbers: `results/tables/sweeps.md`, `results/tables/screening.md`, per-run files in `results/scr_*`, `results/lr_*`.
Learning rates chosen by the val caption loss on 32k pairs: connector 3e-3 (2.321, 2.254, 2.231, 2.244 for
3e-4, 1e-3, 3e-3, 1e-2), LoRA 3e-3 (2.179, 2.154, 2.122, 2.097 for 1e-4 ... 3e-3, still falling at the edge of the
grid). Noise: the baseline with another seed gives 2.195 against 2.194 in loss and 27.9 against 28.7 in BLEU-4, so
loss differences above 0.01 are real and BLEU-4 differences below 1 point are not.

- H1.1 **direction confirmed, size overestimated.** LoRA lowers the val loss by 0.137 (2.194 -> 2.057; predicted
  0.15-0.30), the MLP changes it by +0.003 (predicted below 0.05). The frozen LM reads the 64 vectors much better
  than assumed: the connector-only baseline already has BLEU-4 28.7 on val after 80k pairs.
- H1.2 **half wrong.** Full fine-tuning (lr 5e-5) reaches 2.049, within 0.05 of LoRA as predicted. But its text KL
  is 0.43, lower than LoRA at 3e-3 (0.83), not 3 times higher. The text drift follows the learning rate, not the
  number of trained parameters: LoRA at 1e-3 has the same text KL (0.45) at a slightly worse loss (2.075).
- H1.3 **confirmed for the loss, underestimated for the captions.** 256 tokens: loss -0.060 (predicted 0.03-0.08),
  GPU-minutes 13.8 against 6.9, i.e. 2.0 times (predicted 2-2.5). BLEU-4 rises by 2.4 points and CIDEr by 0.07,
  which is more than "a little": the best captions of the screening. Outside the budget rule, so not our version.
- H1.4 **confirmed.** Average pooling + MLP is 0.022 worse than pixel shuffle + MLP (2.219 against 2.197;
  predicted 0.02-0.06) with 7.5 times fewer connector parameters. BLEU-4 is the same within noise.
- H1.5 **confirmed only at the baseline learning rate.** The resampler at 3e-3 is 0.31 worse (2.503, BLEU-4 20.0).
  With its own learning rate (3e-4) it is 0.058 worse (2.252) and has the same BLEU-4 as the baseline (28.7): the
  predicted 0.10 does not hold. Comparing connectors at one shared learning rate is unfair to those with attention
  layers.
- H1.6 **order confirmed, the permutation gap was badly overestimated.** For every run gap(another image) >
  gap(no image) > gap(permuted) > 0; for the baseline 1.357, 1.272 and 0.010 (predicted 1.0-1.8, 0.7-1.4 and
  0.1-0.4). Shuffling the 64 image tokens costs 0.01 nats: for captions the LM reads them as a bag. The ranking
  of the permutation gaps is the opposite of the prediction: the resampler has the largest (0.084), because each
  query learns its own role, and 256 tokens are at 0.015.
- H1.7 **wrong.** The expected version (MLP + LoRA) is not the one that goes on: the MLP adds nothing (with LoRA it
  is even 0.029 worse than the linear layer), and LoRA at the learning rate chosen by the loss breaks the text-KL
  constraint (0.83 and 1.01). The predicted BLEU-4 levels (13-18 and 18-24) were far too low. See block 1b.

## Block 1b: LoRA only at the image positions (added after the first LoRA result, before these runs)

What was seen so far in block 1: LoRA at the learning rate chosen by the val loss (3e-3) lowers the caption loss by
0.14 nats but moves the LM far from its text behaviour (text KL 0.83 nats per token, more than the ready model's
0.28). The rule of block 2 does not accept this run (text KL above 0.1). Two things are tried before the choice:
lower LoRA learning rates (1e-4, 3e-4, 1e-3 at the screening budget, to see the loss against text KL), and a
variant in which the LoRA update is applied only at the positions of the image tokens, as the visual expert of
CogVLM does with full weights: `h = W x + m · (α/r) B A x`, m = 1 for the 64 image tokens and 0 for text tokens.
Text tokens then go through the frozen LM in every layer; a prompt without an image is processed by the original
weights only.

- **H1.8 Text behaviour is kept exactly.** *Prediction:* text KL is 0 and the top-1 agreement is 100% for the
  image-position LoRA at any learning rate, by construction; this is checked, not assumed.
- **H1.9 Most of the LoRA gain survives.** The frozen text queries read keys and values that the adapted
  projections produce at the image positions in all 32 layers, so the model can still reshape what the text
  tokens see; what it cannot do is change how captions are written. *Prediction:* the image-position LoRA recovers
  40-80% of the caption-loss gain of plain LoRA at the same learning rate (plain LoRA at 3e-3: -0.137 nats), and
  its gap(no image) stays at the baseline level (about 1.27), while plain LoRA lowered it to 0.78 by learning the
  caption style inside the LM.
- **H1.10 Lower learning rates trade loss for text KL monotonically.** *Prediction:* for plain LoRA at 1e-4, 3e-4,
  1e-3 the caption loss rises and the text KL falls as the learning rate falls, and no learning rate gives both a
  text KL below 0.1 and more than half of the loss gain of 3e-3.

### Outcome (block 1b)

| Version (80k pairs, pixel shuffle 4 + linear) | val loss | BLEU-4 | text KL | top-1 agreement | GPU-min |
|---|---|---|---|---|---|
| connector only (baseline) | 2.194 | 28.7 | 0 | 100% | 6.9 |
| LoRA, lr 1e-4 | 2.136 | 28.8 | 0.148 | 84.1% | 7.5 |
| LoRA, lr 3e-4 | 2.110 | 29.3 | 0.304 | 78.3% | 7.8 |
| LoRA, lr 1e-3 | 2.075 | 30.9 | 0.448 | 74.4% | 7.6 |
| LoRA, lr 3e-3 | 2.057 | 30.5 | 0.834 | 68.2% | 7.6 (same host as the baseline: MLP + LoRA run) |
| LoRA at image positions, lr 1e-3 | 2.135 | 29.5 | 0 | 100% | 8.3 |
| **LoRA at image positions, lr 3e-3** | **2.126** | **30.0** | **0** | **100%** | **8.0** |
| LoRA at image positions, lr 1e-2 | 4.211 (diverged) | 10.3 | 0 | 100% | 8.0 |
| LoRA at image positions, attention + MLP projections, lr 3e-3 | 2.116 | 30.5 | 0 | 100% | 11.6 |

- H1.8 **confirmed.** Text KL is exactly 0 and the top-1 agreement 100% for every image-position run, including
  the one whose caption training diverged.
- H1.9 **confirmed.** At lr 3e-3 the image-position LoRA lowers the val loss by 0.067, 49% of the 0.137 of plain
  LoRA (predicted 40-80%), and gains 1.3 BLEU-4 points of the 1.8. Its gap(no image) is 1.34, at the baseline level
  (1.27), while plain LoRA has 0.78: plain LoRA gets a part of its loss gain by learning the caption style inside
  the LM, which helps even without the image; the image-position version can only improve what the frozen text
  path reads from the image tokens.
- H1.10 **confirmed.** Loss and text KL move monotonically in opposite directions with the LoRA learning rate. The
  only setting near the constraint, lr 1e-4, has text KL 0.148 (above 0.1) and 42% of the loss gain of lr 3e-3.
- **Choice by the rule of block 2.** Text KL at most 0.1 excludes every plain LoRA run and the full fine-tuning
  (0.43); GPU-minutes at most 1.3 times the baseline exclude 256 tokens (2.0 times) and the image-position LoRA
  with MLP projections (1.68 times). Among the rest the lowest val loss is the image-position LoRA on the attention
  projections at lr 3e-3 (1.16 times the baseline GPU-minutes): this is our version. Its learning rate is bracketed
  (1e-3 worse, 1e-2 diverges). It differs from the baseline only in the training regime, so no intermediate
  versions are needed to split the gap: the connector part of the gap is zero by construction, and the screening
  says the MLP would not have added anything.

## Block 2: full-budget alignment and the ready model (written before the screening results were seen)

Rule for choosing our version, fixed in advance: among the screening runs take the lowest val caption loss, with
two constraints, GPU-minutes at most 1.3 times the baseline (so the comparison stays "same data, same budget") and
text KL at most 0.1 nats per token (the LM must stay a usable text model). The baseline and the chosen version are
then trained on 290,000 pairs (2 epochs of Flickr30k train). If the chosen version differs from the baseline in
both the connector and the training regime, the two intermediate versions are trained too, so that the gap can be
split between the connector and the regime. The ready model (nanoVLM-460M-8k, same encoder, same LM, pixel shuffle
k = 4 + linear, 64 tokens) is evaluated without training on the same Flickr30k photos with the same prompt and
one 512 x 512 image. Decoding (greedy or 3 beams) is chosen on val, the test split is read once.

- **H2.1 Regime, not connector.** *Prediction:* at the full budget at least 75% of the val-loss gap between our
  version and the baseline comes from training the LM with LoRA and at most 25% from the MLP.
- **H2.2 More data helps the LoRA version more.** From 80k to 290k pairs the baseline improves by 0.05-0.10 nats
  (11.8M parameters behind a frozen LM saturate early), the LoRA version by 0.08-0.15.
- **H2.3 On Flickr30k our models beat the ready model in caption metrics, and this says little.** Our models are
  trained on Flickr30k captions (short, one sentence, a fixed style); the ready model has never been asked for
  this style and writes longer captions. *Prediction on test:* BLEU-4 of the ready model 8-15 against 18-24 for our
  version; CIDEr 0.30-0.50 against 0.50-0.65; teacher-forced loss on the reference captions higher for the ready
  model by more than 0.3 nats. So on this benchmark the "gap from the training data" has the wrong sign: it
  measures the caption style, not how well the model sees.
- **H2.4 The ready model uses the image more.** *Prediction:* its gap(another image) is at least 1.5 times the gap
  of our baseline, and its permuted-token gap is at least 2 times larger (it was trained on tasks where the layout
  matters: documents, charts, counting).
- **H2.5 Beam search helps short captions.** *Prediction:* 3 beams add 1-2 BLEU-4 points on val to our models.
- **H2.6 What the ready model has seen.** Its training set (FineVision) has no Flickr30k caption subset, so the
  Flickr30k test captions are new for it, but it contains many COCO-based subsets (LLaVA-Instruct, ShareGPT4V
  COCO, VQAv2, A-OKVQA, COCO-QA, Visual7W and others). RefCOCO is built on COCO train2014, so *prediction:* the
  ready model has seen most RefCOCO val and test photos (not their referring phrases) during pre-training. This
  cannot be undone and has to be stated next to every number of block 3.

### Outcome (block 2)

Numbers: `results/tables/alignment_val.md`, `results/tables/alignment_test.md`, `results/ready/`,
`results/blind/ready_training_data.json`. Flickr30k test, beam search with 3 beams for our models:

| Model | loss | BLEU-4 | CIDEr | words | gap another image | gap permuted | gap no image | text KL |
|---|---|---|---|---|---|---|---|---|
| Baseline (connector only) | 2.150 | 31.0 | 0.793 | 11.6 | 1.594 | 0.008 | 1.318 | 0 |
| Ours (LoRA at image positions) | 2.065 | 32.0 | 0.819 | 11.9 | 1.681 | 0.004 | 1.402 | 0 |
| Ready model, greedy | 2.427 | 14.5 | 0.236 | 23.5 | 1.331 | 0.015 | 0.862 | 0.276 |

- H2.1 **confirmed, in a stronger form.** The chosen version has the baseline's connector, so the regime explains
  100% of the gap; in the screening the MLP changed the loss by +0.003 alone and by +0.029 together with LoRA.
- H2.2 **direction right, sizes too large.** From 80k to 290k pairs the baseline improves by 0.026 nats on val
  (predicted 0.05-0.10) and our version by 0.041 (predicted 0.08-0.15). Both are close to saturation after one
  third of the budget; the LoRA version does gain more from the extra data.
- H2.3 **confirmed in direction, our levels were underestimated again.** Ready model: BLEU-4 14.5 (predicted 8-15),
  CIDEr 0.24 (predicted 0.30-0.50; lower because its captions are twice as long), loss 0.36 above ours (predicted
  more than 0.3). Our version: BLEU-4 32.0 and CIDEr 0.82 (predicted 18-24 and 0.50-0.65).
- H2.4 **wrong.** The ready model's gap(another image) is 1.33, smaller than the baseline's 1.59, not 1.5 times
  larger; its permutation gap is 0.015, as close to zero as ours. On captions it reads the image tokens as a bag
  just like our models, and a model with a lower loss on the true photo has more to lose from a wrong one. The
  caption gaps are not a measure of "who sees better" across models with different caption styles.
- H2.5 **confirmed.** 3 beams add 1.5 BLEU-4 on val to the baseline (28.9 -> 30.4) and 1.2 to ours (30.9 -> 32.1).
- H2.6 **confirmed, and the leak is larger than predicted.** No Flickr30k caption subset; many COCO-based subsets.
  Beyond the prediction: the training set also contains our two object tasks in the LLaVA format (974
  conversations with "provide the bounding box coordinate of the region this sentence describes", 1,094 with
  "provide a short description for this region", boxes as four floats in [0, 1]).
- **Not predicted: what plain LoRA does to the LM at the full budget.** The plain-LoRA reference (lr 3e-3, 290k
  pairs) has the best captions (val loss 2.010, BLEU-4 32.1 greedy) and text KL 1.11 with 61.8% top-1 agreement.
  Asked "Explain in two sentences why the sky is blue." it answers "A man in a blue shirt is standing in front of
  a blue sky."; asked for a haiku about autumn rain, "A man in a red shirt is walking through the rain." The LM
  has become a captioner. Our version gives the same answers as the original LM, token for token.

## Block 3: fine-tuning to find and describe objects (RefCOCO, everything chosen on val)

Recipe, the same for every run: connector + LoRA (r = 16 on q, k, v, o) on top of the aligned model, image encoder
frozen, the three tasks mixed in one stream (find 120,624 phrases, describe 120,624, scene captions 84,970),
326,000 examples per run (one pass over the mixed stream; for the find-only run it is 2.7 passes over the find
examples). Before the three main runs two probes on 96,000 find-only examples choose the box format (digits on a
0-999 grid, 20 tokens per box, or 1,000 new location tokens, 4 tokens per box), and a third probe checks a higher
LoRA learning rate. The same probe is then started from different alignments, to see which choice of block 1
survives the fine-tuning.

- **H3.1 Digits beat location tokens at this data size.** The 1,000 new embeddings are also the output classes;
  each is a target only about 500 times in a pass over RefCOCO, and neighbouring bins share nothing unless the
  model learns it, while a digit is one of 10 classes seen 150,000 times. *Prediction:* after 96k find examples
  digits are 3-10 Acc@0.5 points above location tokens; both have fewer than 1% unparseable answers; digits are
  about 4 times slower to generate.
- **H3.2 Level.** *Prediction for val Acc@0.5 after the full run:* our version 35-50%, the ready model with the
  same recipe 55-70%, i.e. at least 10 points above ours. Both far above the blind constant box (10.0%).
- **H3.3 At an equal budget the other two tasks do not help finding.** The find-only run sees 2.7 times more find
  examples. *Prediction:* find-only is 2-5 points above the three-task run on find; the three-task run is the only
  one that can describe (its describe and caption metrics are the price).
- **H3.4 The alignment regime washes out, the token layout does not.** Fine-tuning trains LoRA anyway, so whether
  LoRA was used in block 1 should matter little: *prediction* after the same fine-tuning the difference between
  our version and the baseline is below 3 Acc@0.5 points. The connector geometry stays: in the 96k find-only probe
  average pooling is at least 5 points below pixel shuffle, the resampler at least 10 points below, 256 tokens at
  least 3 points above 64 tokens, and no alignment at all is 3-8 points below the aligned start. So the best
  captioner of block 1 is not automatically the best start for boxes.
- **H3.5 Forgetting has the sign of the style.** *Prediction on Flickr30k test:* after the three-task fine-tuning
  our version loses 2-6 BLEU-4 points (COCO captions are shorter and plainer) and its caption loss rises by
  0.1-0.3 nats; the find-only run forgets most (caption loss +0.3 or more, it never sees a caption); the ready
  model, which did not have the Flickr style, gains BLEU-4 after fine-tuning.
- **H3.6 Describing objects.** The generated phrase is given to the best find model (the listener, the same for
  every run). *Prediction:* the listener finds the described object for 45-65% of our phrases, more for the ready
  model; BLEU-4 against the 2-3 reference phrases is low (5-15) for all models, because many different phrases
  single out the same object.

### Outcome (block 3)

Numbers: `results/tables/probes.md`, `transfer.md`, `finetune_val.md`, `find_val.md`, `forgetting.md`, per-run files in
`results/ft_*`, `results/tp_*`, `results/probe_*`, `results/ftlr_*`. Recipe chosen by the probes: LoRA lr 3e-3 (25.8,
32.9, 39.8 and 8.5 for 3e-4, 1e-3, 3e-3, 1e-2), connector lr 3e-4, digits, no flip augmentation.

- H3.1 **wrong at the learning rate where the comparison is clean.** At LoRA lr 1e-3 location tokens and digits are
  level (33.5 against 32.9, McNemar p = 0.21), not 3-10 points apart, and location tokens leave 13.5% of the answers
  unparseable, not under 1%: the model writes a digit in place of a location token (`<loc236><loc608>4<loc999>`),
  a side effect of initialising the new tokens from the digit embeddings. Digits had no unparseable answer in any
  healthy run. Digits were chosen for that reason; the 20.5% of location tokens at lr 3e-3 is a collapsed run and
  does not count as evidence (see the collapses below; that probe was not repeated with another seed).
- H3.2 **levels underestimated, the gap confirmed.** Val Acc@0.5: our version 65.2 (predicted 35-50), the ready
  model 81.5 (predicted 55-70), 16.3 points apart (predicted at least 10).
- H3.3 **not testable with the recipe; right in sign and far too small once it could be tested.** With the recipe
  (LoRA lr 3e-3) the find-only run collapsed (11.4). At lr 1e-3, where both runs are stable (block 3b), find only
  reaches 73.5 against 59.9 for three tasks: 13.6 points, not 2-5.
- H3.4 **confirmed at the full budget, and badly wrong at the probe budget.** After the full three-task
  fine-tuning our version and the baseline alignment are at 65.2 and 65.2 (p = 0.91): the regime washed out, as
  predicted. In the 96k find-only probe the starts are far apart: 39.8 from the baseline, 51.7 from plain LoRA, 60.0
  from our version, and 40.5 from our version with its adapters removed. The prediction "below 3 points" holds
  only for the end point. Geometry: average pooling is 4.9 points below pixel shuffle with the same MLP (49.8 with
  seed 1 against 54.7; predicted at least 5; its seed-0 run collapsed to 14.9), the resampler is 7.6 points below
  the linear connector (32.2 against 39.8; predicted at least 10), 256 tokens are 3.4 points above the 64-token MLP
  (predicted at least 3); no alignment is 2.2 points below the baseline alignment (predicted 3-8). Not predicted:
  the MLP connector, equal to the linear one for captions, is 15 points better as a start for boxes (54.7 against
  39.8). The best captioner (plain LoRA) is not the best start. (Seed repeats of two of these probes: block 3b.)
- H3.5 **confirmed.** Flickr30k test after the three-task fine-tuning: our version loses 6.1 BLEU-4 points (31.0 to
  24.9; predicted 2-6) and 0.24 nats (predicted 0.1-0.3); the ready model gains 12.6 BLEU-4 points (14.5 to 27.1).
  The find-only model (lr 1e-3, block 3b) forgets most, as predicted, and more than predicted: its caption loss
  rises by 2.13 nats (2.065 to 4.199; predicted 0.3 or more) and BLEU-4 is 0.0, because it answers the caption
  prompt with a box.
- H3.6 **confirmed, with a caveat about the listener.** The listener (our three-task model, 65.2% on human
  phrases) finds the described object for 64.3% of our phrases and 66.1% of the ready model's (predicted 45-65,
  more for the ready model); BLEU-4 is 15.9 and 17.1 (predicted 5-15). The generated phrases are found as often as
  human phrases, so the metric is capped by the listener and separates the speakers poorly.
- **Not predicted: collapses.** At LoRA lr 3e-3 three runs of this block had a loss spike they did not recover
  from: the find-only main run (first spike at step 560 of 5,093; it ends at 11.4, the same with another photo:
  an image-blind model at the level of the constant box), the pooling probe (14.9; 49.8 with another seed) and the
  location-token probe (20.5). The learning rate was chosen on one seed of a short probe and sits one step below
  the value where everything collapses (1e-2: 8.5). Block 3b follows this up.

## Block 3b: the find-only run at a lower learning rate (added after the find-only runs at lr 3e-3 failed, before these runs)

What happened first: with the recipe of block 3 (LoRA lr 3e-3) the find-only run collapsed (seed 0: first loss
spike at step 560 of 5,093, final Acc@0.5 11.4). A second seed had the same onset by step 1,000 (val find loss
1.07 at step 500 and 1.26 at step 1,000, gradient norm 4.4 against 0.12) and was stopped there to save the budget,
so its end point is unknown. The three three-task runs at the same learning rate also have loss jumps (0.26, 0.56
and 2.62) and recover from them. At lr 3e-3 the question "do the tasks help each other" therefore has only a
stability answer. To compare accuracy, the pair is repeated at LoRA lr 1e-3 with nothing else changed (our
alignment, 326,000 examples, connector lr 3e-4, seed 0): find only, and all three tasks.

- **H3b.1 Stability.** In the 96k probes no run at lr 1e-3 had a loss jump above 0.1. *Prediction:* both runs train
  without a collapse; the largest jump of the training loss over its running minimum stays under 0.3.
- **H3b.2 Level at lr 1e-3.** In the 96k probe lr 1e-3 was 7 points behind 3e-3 (32.9 against 39.8); with 3.4
  times the budget most of that should close. *Prediction:* three tasks at lr 1e-3 reach 58-66% Acc@0.5 on val
  (65.2 at lr 3e-3).
- **H3b.3 Find only against three tasks (H3.3 again, now testable).** The find-only run sees 2.7 times more find
  examples. *Prediction:* at lr 1e-3 find-only is 2-5 points above three tasks on val (McNemar p < 0.01), and the
  same sign on testA and testB.
- **H3b.4 Forgetting of the find-only model.** It never sees a caption during the fine-tuning. *Prediction:* on
  Flickr30k test its caption loss rises by at least 0.3 nats and BLEU-4 falls below 15 (after three tasks: 24.9).
- **H3b.5 Seed repeats of three probes at lr 3e-3** (baseline start, our start, location tokens; seed 1).
  *Prediction:* a run without a loss jump above 0.5 lands within 3 points of its seed-0 value (39.8 and 60.0); the
  location-token probe, if it stays healthy, reaches 35-45 with under 5% unparsed answers.

### Outcome (block 3b)

Numbers: `results/ft_mine_find_lr1e-3`, `results/ft_mine_lr1e-3`, `results/tables/find_only_pairs.json`,
`stability.md`, `transfer.md`.

| LoRA lr | three tasks, val Acc@0.5 | find only, val Acc@0.5 |
|---|---|---|
| 3e-3 (recipe) | 65.2 | 11.4 (collapsed) |
| 1e-3 | 59.9 | 73.5 |

- H3b.1 **confirmed.** The largest loss jump is 0.03 for find only and 0.13 for three tasks; neither run collapses.
- H3b.2 **confirmed, at the low end.** Three tasks at lr 1e-3 reach 59.9% (predicted 58-66), 5.3 points below the
  same run at 3e-3 (McNemar p = 1e-39). For the mixed stream the recipe's learning rate was the right one.
- H3b.3 **right in sign, wrong in size.** Find only is 13.6 points above three tasks at the same learning rate
  (predicted 2-5; 1,956 against 486 phrases, p = 7e-208), 11.4 on testA and 14.0 on testB. The prediction counted
  the 2.7 times more find examples as a small advantage; it is the main factor. The other two tasks do not help
  finding at an equal budget, they take two thirds of it. The find loss on val hides the difference (0.941 for
  find only, 0.942 for three tasks at 3e-3, 0.963 at 1e-3).
- H3b.4 **confirmed and exceeded.** Caption loss on Flickr30k test 2.065 → 4.199 (+2.13 nats; predicted at least
  0.3), BLEU-4 0.0 (predicted below 15): the model answers the caption prompt with a box. Its gap(another image)
  is still 1.03 nats, so the image is still read; what is gone is every answer that is not a box.
- H3b.5 **wrong, and the consequence reaches back to block 3.** Our start with seed 1 gives 53.2 with a loss jump
  of 0.30 (seed 0: 60.0, no jump): 6.8 points apart with a jump under 0.5, not within 3. The baseline start with
  seed 1 has a jump of 1.93 at step 180 and ends at 25.9 (seed 0: 39.8). The location-token repeat was not run
  (budget). So (1) the probe that chose LoRA lr 3e-3 over 1e-3 (39.8 against 32.9) does not repeat: with seed 1 it
  is 25.9, and the choice was inside the seed noise; (2) in the transfer table of block 3 only differences well
  above 10 points can be read. The order "our start above the baseline start" holds for both seeds (53.2 and 60.0
  against 25.9 and 39.8); the order among our version, plain LoRA, the MLP connector and 256 tokens is not
  established.

## Block 4: does the model look at the image, and the test splits

- **H4.1 The fine-tuned model without the image is better than the constant box.** A phrase alone often says where
  to look. *Prediction:* with a zero image the model gives 15-25% Acc@0.5 on val (constant box 10.0%); on phrases
  with "left" or "right" 25-35%, on phrases without spatial words about the constant-box level.
- **H4.2 Boxes need the layout, captions did not.** *Prediction:* with permuted image tokens Acc@0.5 falls to the
  level of the zero image (within 5 points), a much larger relative loss than for captions in block 1; with
  another image it is also within 5 points of the zero image.
- **H4.3 Flip test.** Mirroring the photo and swapping "left" and "right" in the phrase should mirror the box.
  *Prediction:* 60-75% of the answers of our version are consistent (the mirrored first box and the second box have
  IoU >= 0.5), more for the ready model. Mirroring only the photo: on phrases with "left" or "right" Acc@0.5 against
  the mirrored box falls by at least 25 points (the words now point to the other side), on the other phrases it
  changes by less than 3 points.
- **H4.4 Where the errors are.** *Prediction:* Acc@0.5 grows with the box size (small boxes, under 5% of the image,
  below 20%; large boxes, over 20%, above 60%); it falls with the number of same-category objects (5 or more: at
  least 15 points below 2); phrases with spatial words are 5-10 points easier for our version, because 64 tokens
  carry position better than fine attributes; the ready model wins most on small objects and on phrases without
  spatial words.
- **H4.5 Test.** *Prediction:* testA (people) is 3-8 points above testB for both models; the ready model beats our
  version on both with McNemar p < 0.001; the bootstrap-over-images interval is 1.3-1.7 times wider than the
  binomial one (H0.2).

### Outcome (block 4)

Numbers: `results/tables/visual_gaps_val.md`, `flip_val.md`, `error_slices_val.md`, `find_testA.md`, `find_testB.md`,
`test_pairs.json`, `results/blind/constant_box.json`.

| val Acc@0.5 | true image | another image | permuted tokens | zero image | constant box |
|---|---|---|---|---|---|
| Ours, three tasks | 65.2 | 8.0 | 47.1 | 12.6 | 10.0 |
| Ready model, three tasks | 81.5 | 7.5 | 72.6 | 9.6 | 10.0 |

- H4.1 **wrong: the blind model is barely above the constant box.** With a zero image our model gets 12.6%
  (predicted 15-25): 14.7% on phrases with "left" or "right" (predicted 25-35) and 10.6% on the others (predicted
  about the constant box, 10.0: correct). 43% of its answers to a zero image are one box, the whole image: a zero
  image is an input it has never seen, and it falls back to a default instead of using the phrase. This is the
  weakness of zeros as a test, seen directly.
- H4.2 **wrong for the permutation, right for another image.** Another image gives 8.0%, within 5 points of the
  zero image and below the constant box. Permuted tokens give 47.1%, 34 points above the zero image, not within 5:
  the model loses 18 points, not everything. Position is carried mostly inside the tokens (the encoder's position
  embeddings survive the projection) and only partly by their order. For the ready model the loss is 9 points.
- H4.3 **confirmed.** Consistent answers: 73.2% [71.8, 74.5] for ours (predicted 60-75) and 86.0% for the ready
  model. Mirroring only the photo: on phrases with "left" or "right" Acc@0.5 falls from 70.8 to 2.7 (predicted a
  fall of at least 25 points), on the others it moves from 60.2 to 60.5 (predicted less than 3).
- H4.4 **mostly confirmed.** By box size: 30.6 / 57.3 / 80.3% for small / medium / large (predicted below 20 and
  above 60: small objects are better than predicted). 5 or more same-category objects: 56.1 against 73.5 for 2,
  17 points lower (predicted at least 15). Spatial words: with the broad list the difference is 0.8 points, not
  5-10; with "left" / "right" only it is 10.6. The ready model wins most on small objects (+23.0) and on phrases
  without spatial words (+19.1 against +14.8), as predicted.
- H4.5 **confirmed except for the size of the testA-testB difference.** testA is above testB by 12.7 points for
  our model (71.6 and 58.9) and by 9.0 for the ready model (85.4 and 76.4); predicted 3-8. The ready model beats
  ours with McNemar p = 1e-124 on testA and 2e-134 on testB. The bootstrap-over-images interval is 1.57-1.67
  times wider than the binomial one on the test splits and 1.75-1.84 times on val (predicted 1.3-1.7).
- H0.1, the part left open: the constant box gives 11.4% on testA and 10.1% on testB, a difference of 1.3 points,
  not the predicted 3 or more.
- Three tasks against find only on the test splits (the pair of block 3b, both at LoRA lr 1e-3): find only is
  ahead by 11.4 points on testA and 14.0 on testB (McNemar p = 1e-84 and 3e-99), as on val (13.6).

## Block 5 (optional part): GRPO with an IoU reward

Start: the best fine-tuned find model. Policy: the same model sampling boxes at temperature 1. Groups of 8 samples
per phrase, reward = IoU with the true box (0 for an unparseable answer), advantage = (reward - group mean) /
group std, groups with equal rewards are skipped, only LoRA is trained.

- **H5.1 A small but real gain.** Supervised training optimises the likelihood of digits, GRPO the metric itself.
  *Prediction:* +1 to +3 Acc@0.5 points and +0.01 to +0.03 mean IoU on val after 400 steps of 32 phrases; the gain
  comes from near misses (the share of answers with IoU in 0.3-0.5 falls).
- **H5.2 Empty groups.** *Prediction:* under 10% of the groups are skipped at the start (sampling 12 digits at
  temperature 1 rarely gives 8 identical boxes) and the share grows as the policy sharpens.
- **H5.3 Reward hacks to check.** (a) Inflated boxes: a bigger box is a safer bet when the model is unsure;
  *prediction:* the median ratio of predicted to true box area grows by 2-8% and the share of whole-image boxes
  stays below 1%. (b) Format: the reward has no bonus for a valid answer, so the share of unparseable answers and
  of answers with extra text should stay at the supervised level. (c) Threshold gaming is impossible with a
  continuous IoU reward, so mean IoU must move together with Acc@0.5; if Acc@0.5 rose while mean IoU fell, the
  reward would be suspect.
- **H5.4 Significance.** *Prediction:* McNemar's exact test on val (10,834 phrases, before against after) gives
  p < 0.05 only if the gain is at least 1 point.

### Outcome (block 5)

Numbers: `results/tables/grpo_val.md`, `grpo_val_pairs.json`, `grpo_test_pairs.json`, per-run files in
`results/grpo_lr1e-4` and `results/grpo_lr3e-4` (`before_after.json`, `val_curve.csv`, `train_curve.csv`). Start:
the three-task model of block 3 (65.2 on val). Two learning rates were run, 1e-4 and 3e-4; they end at 69.3 and
68.9 on val (paired difference 0.4 points [−0.1, 1.0], McNemar p = 0.07) and 1e-4 is the one reported on the test
splits.

- H5.1 **the gain is larger than predicted.** Val Acc@0.5 65.2 → 69.3, +4.1 points (predicted +1 to +3); mean IoU
  0.557 → 0.584, +0.027 (predicted +0.01 to +0.03). The source is as predicted: 684 of the 879 phrases that became
  right had IoU 0.3-0.5 before, and the share of answers in that band falls from 16.0% to 15.2%. On the test
  splits the gain is +2.4 points on testA and +4.5 on testB. The supervised stage ended with its learning rate at
  zero and a find loss that was still falling slowly, so it had not used up what the data could give; whether the
  gain belongs to the reward or to 400 more steps on find phrases is what the control below answers.
- H5.2 **confirmed.** 1.3% of the groups are skipped in the first 100 steps and 2.0% in the last 100 (predicted
  under 10%, growing as the policy sharpens). 8 samples are 7.99 different answers on average.
- H5.3 (a) **inflation is there, a little above the predicted range.** The median ratio of predicted to true area
  grows from 1.006 to 1.104, about 10% (predicted 2-8%); whole-image boxes fall from 1.3% to 0.4% (predicted to
  stay under 1%). Not predicted: the price on small objects, where Acc@0.5 falls from 30.6 to 26.1 (222 phrases)
  while medium and large boxes gain 4.1 and 4.7 points. (b) **confirmed:** no unparsed greedy answers before or
  after, 3 of 10,834 with extra text after. (c) **confirmed:** mean IoU and the accuracy at 0.3, 0.5, 0.75 and 0.9
  all rise together.
- H5.4 **consistent with the prediction, which this result cannot test.** The gain is 4.1 points and McNemar's
  p is 4e-35 (879 against 434 phrases); no run with a gain under 1 point exists to check the other half.
- The control that separates the reward from the extra steps is block 5b.

## Block 5b: a supervised control for GRPO (added after the GRPO result, before this run)

GRPO gained 4.1 points with 400 steps on 12,800 train phrases, and the supervised find loss was still falling
slowly when the supervised stage ended (0.944 to 0.942 over its last 600 steps, with the learning rate at zero).
The control trains the same start for the same 400 steps of 32 phrases, in the same order, with the supervised
loss: a fresh LoRA at lr 1e-4, connector frozen (cosine schedule with warm-up, where GRPO has a constant rate).

- **H5b.1 The reward, not the extra steps.** *Prediction:* the control gains 0.5-1.5 Acc@0.5 points on val, clearly
  less than GRPO (+4.1), and McNemar between GRPO and the control gives p < 0.001.
- **H5b.2 No inflation without the reward.** *Prediction:* the median ratio of predicted to true area stays within
  1.00-1.03 for the control (1.104 after GRPO). If the control gains as much as GRPO, the GRPO gain has to be
  credited to more find training and not to the IoU reward.

### Outcome (block 5b)

Numbers: `results/ctrl_sup_find`, `results/tables/grpo_control_pairs.json`.

- H5b.1 **confirmed.** The supervised control moves val Acc@0.5 from 65.2 to 65.8, +0.6 points (predicted 0.5-1.5;
  238 phrases become right and 172 wrong, McNemar p = 0.001, paired interval over images [0.2, 1.0]). GRPO is 3.5
  points above the control on the same phrases ([2.8, 4.3], 820 against 441, p = 8e-27). The gain of GRPO is not
  the gain of 400 more steps on find phrases.
- H5b.2 **confirmed.** The median ratio of predicted to true area after the control is 1.006, the same as before
  (1.104 after GRPO), and whole-image boxes stay at 1.2%. Larger boxes are what the IoU reward adds; likelihood
  training on the same phrases does not produce them.

## Block 5c: GRPO from the best find model (added after the find-only run at lr 1e-3, before this run)

The find-only model at LoRA lr 1e-3 reaches 73.5% on val, above the three-task model that GRPO started from (65.2,
69.3 after GRPO). The same GRPO recipe (lr 1e-4, the value chosen on val in block 5; 400 steps of 32 phrases, groups
of 8) is run from it.

- **H5c.1 A smaller gain.** This model saw every find phrase 2.7 times and its val find loss had already turned up
  (0.927 at step 3,500, 0.941 at the end), so its greedy boxes should have less to correct. *Prediction:* +1 to +3
  Acc@0.5 points on val (the three-task start gained 4.1), McNemar p < 0.01, mean IoU up by 0.01-0.02.
- **H5c.2 The same side effects.** *Prediction:* the median ratio of predicted to true area grows by 5-10% again;
  no unparsed answers; 2-6% of the groups are skipped, more than from the three-task start, because a model
  trained longer on boxes samples less diverse answers.

### Outcome (block 5c)

Numbers: `results/grpo_find`, `results/tables/grpo_find_val.md`, `grpo_find_pairs.json`.

- H5c.1 **direction right, the gain just under the predicted range.** Val Acc@0.5 73.5 → 74.3, +0.85 points
  (predicted +1 to +3; 439 phrases become right and 347 wrong, McNemar p = 0.001, paired interval [0.2, 1.5]); mean
  IoU +0.010 (predicted 0.01-0.02). On the test splits +1.5 (testA) and +1.8 (testB), p = 2e-6 and 5e-6. The gain is
  about five times smaller than from the three-task start, as the reasoning said: this model has fewer near misses
  to correct (12.0% of answers with IoU 0.3-0.5 against 16.0%).
- H5c.2 **wrong in three details.** The median area ratio grows by 3.7% (1.012 → 1.049), less than the predicted
  5-10%. The format does not stay untouched: 4 unparsed answers, 26 with extra text and 10 with swapped corners of
  10,834 after GRPO (0, 0 and 1 before). And fewer groups are skipped than from the three-task start, not more
  (0.8% in the first 100 steps, 1.6% in the last; 1.3% and 2.0% there): 8 samples are still 7.99 different boxes,
  so a longer supervised training did not make the sampled boxes less diverse. Not predicted again: small objects
  lose 9.9 points (44.1 → 34.2), medium and large gain about 1.

