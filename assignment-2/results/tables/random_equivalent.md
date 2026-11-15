
**DINOv2 ViT-S/14**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 28 | 46 | 91 | 200 | 326 | > 672 |
| Uncertainty top-B (BALD) | 28 | 32 | 45 | 85 | 274 | > 672 |
| MaxHerding | 28 | 61 | 106 | 223 | 378 | 561 |
| UHerding (entropy) | 28 | 61 | 129 | 264 | 333 | > 672 |
| UHerding (BALD) | 28 | 50 | 91 | 212 | 324 | > 672 |
| TypiClust | 30 | 58 | 100 | 199 | 309 | 431 |
| ProbCover | < 21 | 32 | 50 | 138 | 310 | 566 |
| BADGE | 28 | 51 | 97 | 219 | 359 | > 672 |

**DINOv3 ViT-S/16**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 33 | 48 | 105 | 194 | 334 | > 672 |
| Uncertainty top-B (BALD) | 33 | 42 | 70 | 138 | 306 | > 672 |
| MaxHerding | 33 | 66 | 98 | 198 | 442 | 419 |
| UHerding (entropy) | 33 | 61 | 113 | 221 | 361 | > 672 |
| UHerding (BALD) | 33 | 54 | 85 | 174 | 310 | 654 |
| TypiClust | 36 | 57 | 92 | 166 | 309 | 516 |
| ProbCover | < 21 | 42 | 52 | 124 | 292 | 498 |
| BADGE | 33 | 58 | 116 | 248 | 401 | > 672 |

**DINO ViT-S/16**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 26 | 42 | 84 | 144 | 274 | > 672 |
| Uncertainty top-B (BALD) | 26 | 36 | 63 | 122 | 298 | > 672 |
| MaxHerding | 26 | 47 | 102 | 206 | 320 | 526 |
| UHerding (entropy) | 26 | 42 | 100 | 183 | 352 | > 672 |
| UHerding (BALD) | 26 | 42 | 79 | 173 | 337 | > 672 |
| TypiClust | 26 | 47 | 90 | 167 | 282 | 450 |
| ProbCover | 22 | 35 | 89 | 176 | 360 | 671 |
| BADGE | 26 | 47 | 90 | 187 | 362 | > 672 |

**DINOv2 ViT-S/14 + registers**: images Random needs to match the method's mIoU at each budget

| Method | 21 | 42 | 84 | 168 | 336 | 672 |
|---|---|---|---|---|---|---|
| Uncertainty top-B (entropy) | 46 | 70 | 123 | 207 | 331 | > 672 |
| MaxHerding | 46 | 68 | 113 | 249 | 329 | 423 |
| UHerding (entropy) | 46 | 70 | 123 | 273 | 466 | > 672 |
