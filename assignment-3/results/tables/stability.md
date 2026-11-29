| run                                       |   steps |   largest loss jump |   largest gradient norm |   val Acc@0.5 |
|:------------------------------------------|--------:|--------------------:|------------------------:|--------------:|
| ours, three tasks                         |    5093 |                0.26 |                     2.3 |          65.2 |
| ready model, three tasks                  |    5093 |                2.62 |                    17.9 |          81.5 |
| baseline alignment, three tasks           |    5093 |                0.56 |                     3.2 |          65.2 |
| ours, find only, LoRA lr 3e-3 (collapsed) |    5093 |                5.57 |                 14902.4 |          11.4 |
| ours, find only, LoRA lr 1e-3             |    5093 |                0.03 |                     0.3 |          73.5 |
| ours, three tasks, LoRA lr 1e-3           |    5093 |                0.13 |                     0.3 |          59.9 |
