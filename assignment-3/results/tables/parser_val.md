| run                                       |   extra_text |   extra_numbers |   missing |   out_of_range |   swapped |   empty |
|:------------------------------------------|-------------:|----------------:|----------:|---------------:|----------:|--------:|
| ours, three tasks                         |         0    |            0    |      0    |              0 |      0    |    0    |
| ready model, three tasks                  |         0    |            0    |      0    |              0 |      0    |    0    |
| baseline alignment, three tasks           |         0    |            0    |      0    |              0 |      0    |    0    |
| ours, find only, LoRA lr 1e-3             |         0    |            0    |      0    |              0 |      0.01 |    0    |
| ours, three tasks, LoRA lr 1e-3           |         0    |            0    |      0    |              0 |      0    |    0    |
| ours, find only, LoRA lr 3e-3 (collapsed) |         0.08 |            0    |      0.04 |              0 |      0    |    0.01 |
| ours, three tasks + GRPO, lr 1e-4         |         0.03 |            0    |      0    |              0 |      0    |    0    |
| ours, three tasks + GRPO, lr 3e-4         |         0.02 |            0.01 |      0    |              0 |      0    |    0    |
| ours, find only + GRPO, lr 1e-4           |         0.24 |            0.05 |      0.04 |              0 |      0.09 |    0    |
