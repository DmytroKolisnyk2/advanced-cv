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
