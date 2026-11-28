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
