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
