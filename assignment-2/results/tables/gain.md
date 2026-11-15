
**DINO ViT-S/16**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +1.5 | +0.1 | +0.0 | -2.2 | -2.0 | +0.3 |
| Uncertainty top-B (BALD) | +1.5 | -1.0 | -3.9 | -4.5 | -1.2 | +0.6 |
| MaxHerding | +1.5 | +1.4 | +2.8 | +2.0 | -0.5 | -1.7 |
| UHerding (entropy) | +1.5 | +0.1 | +2.4 | +0.8 | +0.3 | +0.4 |
| UHerding (BALD) | +1.5 | -0.0 | -0.7 | +0.3 | +0.0 | +0.8 |
| TypiClust | +1.6 | +1.5 | +0.9 | -0.1 | -1.7 | -2.7 |
| ProbCover | +0.3 | -1.2 | +0.8 | +0.4 | +0.5 | -0.0 |
| BADGE | +1.5 | +1.4 | +0.9 | +1.0 | +0.5 | +0.3 |

**DINOv2 ViT-S/14**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +4.9 | +2.0 | +2.0 | +2.4 | -0.4 | +1.0 |
| Uncertainty top-B (BALD) | +4.9 | -4.4 | -14.5 | -16.1 | -2.9 | +0.2 |
| MaxHerding | +4.9 | +9.0 | +5.5 | +4.0 | +0.3 | -0.4 |
| UHerding (entropy) | +4.9 | +8.9 | +10.2 | +6.4 | -0.1 | +0.8 |
| UHerding (BALD) | +4.9 | +4.2 | +1.8 | +3.3 | -0.5 | +0.5 |
| TypiClust | +6.0 | +7.7 | +4.0 | +2.4 | -1.2 | -1.0 |
| ProbCover | -5.8 | -4.4 | -12.1 | -4.6 | -1.1 | -0.4 |
| BADGE | +4.9 | +4.4 | +3.4 | +3.8 | +0.1 | +0.4 |

**DINOv2 ViT-S/14 + registers**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +11.9 | +10.7 | +9.0 | +3.6 | -0.3 | +0.7 |
| MaxHerding | +11.9 | +10.0 | +7.0 | +6.9 | -0.4 | -1.3 |
| UHerding (entropy) | +11.9 | +10.6 | +9.2 | +8.5 | +0.9 | +0.8 |

**DINOv3 ViT-S/16**: gain over Random in mIoU points (mean over seeds)

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | +6.0 | +2.9 | +5.2 | +2.7 | -0.1 | +0.7 |
| Uncertainty top-B (BALD) | +6.0 | +0.0 | -4.1 | -4.6 | -1.7 | +0.2 |
| MaxHerding | +6.0 | +9.9 | +3.5 | +3.1 | +0.8 | -1.3 |
| UHerding (entropy) | +6.0 | +8.2 | +7.0 | +5.1 | +0.2 | +0.2 |
| UHerding (BALD) | +6.0 | +5.3 | +0.2 | +0.7 | -1.5 | -0.1 |
| TypiClust | +7.5 | +6.7 | +2.0 | -0.3 | -1.5 | -0.7 |
| ProbCover | -2.3 | +0.1 | -10.3 | -7.1 | -2.6 | -0.9 |
| BADGE | +6.0 | +7.1 | +7.6 | +7.3 | +0.5 | +0.5 |
