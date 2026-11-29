| start                                                    |   caption val loss of the start |   find Acc@0.5 | 95% CI, images   |   mean IoU |   unparsed, % |   GPU-min |
|:---------------------------------------------------------|--------------------------------:|---------------:|:-----------------|-----------:|--------------:|----------:|
| no alignment (random linear connector)                   |                                 |           37.6 | [36.2, 39.0]     |      0.385 |          0    |       9.1 |
| pixel shuffle 4 + linear, connector only (baseline)      |                           2.194 |           39.8 | [38.3, 41.3]     |      0.4   |          0    |       8.6 |
| pixel shuffle 4 + MLP                                    |                           2.197 |           54.7 | [53.1, 56.2]     |      0.49  |          0    |       9.1 |
| average pool 4 + MLP (collapsed)                         |                           2.219 |           14.9 | [13.8, 15.9]     |      0.225 |          0.03 |       9.1 |
| average pool 4 + MLP, seed 1                             |                           2.219 |           49.8 | [48.3, 51.3]     |      0.465 |          0    |       8.5 |
| resampler, 64 queries                                    |                           2.252 |           32.2 | [30.8, 33.6]     |      0.349 |          0    |       9.1 |
| pixel shuffle 2 + MLP (256 tokens)                       |                           2.134 |           58.1 | [56.6, 59.7]     |      0.515 |          0    |      18   |
| baseline + LoRA                                          |                           2.057 |           51.7 | [50.2, 53.2]     |      0.48  |          0    |      14   |
| baseline + LoRA at image positions (ours)                |                           2.126 |           60   | [58.4, 61.5]     |      0.527 |          0    |       9.6 |
| ours, image-position adapters removed before fine-tuning |                           2.126 |           40.5 | [39.1, 42.0]     |      0.403 |          0    |       8.5 |
