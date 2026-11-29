| start                                     | caption val loss of the start   |   find Acc@0.5 | 95% CI, images   |   mean IoU |   unparsed, % |   GPU-min |
|:------------------------------------------|:--------------------------------|---------------:|:-----------------|-----------:|--------------:|----------:|
| digits, LoRA lr 3e-4                      |                                 |           25.8 | [24.6, 27.1]     |      0.317 |          0    |       8.6 |
| digits, LoRA lr 1e-3                      |                                 |           32.9 | [31.6, 34.3]     |      0.361 |          0    |       8.9 |
| digits, LoRA lr 3e-3                      |                                 |           39.8 | [38.3, 41.3]     |      0.4   |          0    |       8.6 |
| digits, LoRA lr 1e-2                      |                                 |            8.5 | [7.7, 9.4]       |      0.226 |          0.07 |       9.2 |
| digits, LoRA lr 3e-3, connector lr 3e-3   |                                 |           35.8 | [34.3, 37.2]     |      0.376 |          0    |       8.6 |
| digits, LoRA lr 1e-3, flip augmentation   |                                 |           32.8 | [31.4, 34.1]     |      0.362 |          0    |      13.9 |
| location tokens, LoRA lr 1e-3             |                                 |           33.5 | [32.1, 35.0]     |      0.351 |         13.46 |      12.7 |
| location tokens, LoRA lr 3e-3 (collapsed) |                                 |           20.5 | [19.3, 21.8]     |      0.288 |          0    |       7.8 |
