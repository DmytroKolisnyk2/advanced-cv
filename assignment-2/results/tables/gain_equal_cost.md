
**DINOv2 ViT-S/14**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +6.2 | +9.4 | +7.0 | +4.4 | +0.1 | +1.0 |
| Uncertainty top-B (BALD) | +5.1 | -3.1 | -14.6 | -13.7 | -2.4 | +0.1 |
| MaxHerding | +6.2 | +9.1 | +4.1 | +4.0 | +0.4 | n/a |
| UHerding (entropy) | +6.3 | +9.9 | +10.2 | +6.9 | +0.1 | +0.8 |
| UHerding (BALD) | +5.8 | +4.8 | +0.3 | +3.5 | -0.3 | +0.3 |
| TypiClust | n/a | +6.5 | +2.1 | +1.0 | -1.7 | -1.1 |
| ProbCover | -4.2 | -5.5 | -12.9 | -4.3 | -1.1 | n/a |
| BADGE | +6.0 | +7.0 | +6.0 | +5.1 | +0.4 | +0.4 |

**DINOv3 ViT-S/16**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | n/a | +11.0 | +10.4 | +5.6 | +0.4 | +0.7 |
| Uncertainty top-B (BALD) | n/a | +0.5 | -4.9 | -3.8 | -1.2 | +0.1 |
| MaxHerding | n/a | +7.8 | +1.7 | +3.3 | +0.8 | n/a |
| UHerding (entropy) | n/a | +7.7 | +5.4 | +6.7 | +0.5 | +0.1 |
| UHerding (BALD) | n/a | +3.2 | -2.6 | +1.5 | -1.0 | -0.2 |
| TypiClust | n/a | +3.0 | -2.0 | -3.2 | -3.3 | -1.1 |
| ProbCover | n/a | -3.1 | -11.5 | -8.0 | -2.3 | n/a |
| BADGE | n/a | +7.8 | +9.4 | +8.1 | +0.7 | +0.5 |

**DINO ViT-S/16**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | n/a | +3.9 | +1.2 | -1.1 | -1.4 | +0.1 |
| Uncertainty top-B (BALD) | n/a | -0.8 | -3.3 | -3.7 | -1.0 | +0.2 |
| MaxHerding | n/a | +1.0 | +2.6 | +2.7 | +0.3 | n/a |
| UHerding (entropy) | n/a | -0.5 | +2.8 | +1.8 | +0.6 | n/a |
| UHerding (BALD) | n/a | -0.5 | -1.9 | +0.8 | +0.1 | +0.6 |
| TypiClust | n/a | +1.2 | +0.8 | -0.1 | -1.8 | -3.0 |
| ProbCover | n/a | -2.0 | -1.3 | -0.3 | +0.5 | n/a |
| BADGE | n/a | +2.7 | +1.5 | +1.7 | +0.8 | +0.2 |

**DINOv2 ViT-S/14 + registers**: gain over Random at equal instance-outline cost, mIoU points (column = Random's budget; Random's outline in k px in brackets)

| Method | 21 (33k) | 42 (69k) | 84 (135k) | 168 (284k) | 336 (573k) | 672 (1125k) |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | n/a | +15.4 | +12.3 | +5.5 | +0.0 | +0.6 |
| MaxHerding | n/a | +10.1 | +5.3 | +6.9 | -0.3 | n/a |
| UHerding (entropy) | n/a | +10.3 | +8.6 | +9.5 | +1.2 | +0.8 |
