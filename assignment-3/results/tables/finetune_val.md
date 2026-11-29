| run                                       |   find Acc@0.5 |   find mean IoU |   describe: listener Acc@0.5 |   describe BLEU-4 |   scene BLEU-4 |   scene CIDEr |
|:------------------------------------------|---------------:|----------------:|-----------------------------:|------------------:|---------------:|--------------:|
| ours, three tasks                         |           65.2 |           0.557 |                         64.3 |              15.9 |           33.5 |         1.091 |
| ready model, three tasks                  |           81.5 |           0.684 |                         66.1 |              17.1 |           37.6 |         1.223 |
| baseline alignment, three tasks           |           65.2 |           0.559 |                         65.9 |              14.7 |           33.2 |         1.075 |
| ours, find only, LoRA lr 1e-3             |           73.5 |           0.614 |                              |                   |                |               |
| ours, three tasks, LoRA lr 1e-3           |           59.9 |           0.525 |                              |                   |                |               |
| ours, find only, LoRA lr 3e-3 (collapsed) |           11.4 |           0.23  |                              |                   |                |               |
| ours, three tasks + GRPO, lr 1e-4         |           69.3 |           0.584 |                              |                   |                |               |
| ours, three tasks + GRPO, lr 3e-4         |           68.9 |           0.585 |                              |                   |                |               |
| ours, find only + GRPO, lr 1e-4           |           74.3 |           0.624 |                              |                   |                |               |
