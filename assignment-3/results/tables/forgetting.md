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
