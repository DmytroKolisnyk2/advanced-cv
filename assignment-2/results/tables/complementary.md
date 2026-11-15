
**DINO ViT-S/16, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 0.2 | 24.4 | 4.2 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.1 |
| Uncertainty top-B (BALD) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| MaxHerding | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| UHerding (entropy) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| UHerding (BALD) | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |
| TypiClust | 0.1 | 27.6 | 6.2 | 16.0 | 0.0 | 67.0 | 36.5 | 0.1 |
| ProbCover | 0.0 | 28.1 | 3.9 | 15.0 | 0.0 | 95.0 | 45.5 | 0.2 |
| BADGE | 0.2 | 27.4 | 5.4 | 17.0 | 0.0 | 67.0 | 33.4 | 0.0 |

**DINO ViT-S/16, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 6.6 | 38.8 | 3.9 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 6.5 | 38.0 | 4.1 | 19.3 | 0.3 | 192.7 | 119.5 | 0.0 |
| Uncertainty top-B (BALD) | 3.9 | 35.8 | 3.9 | 19.3 | 0.3 | 185.0 | 127.8 | 0.0 |
| MaxHerding | 7.2 | 41.8 | 4.5 | 20.0 | 2.0 | 215.0 | 135.8 | 0.1 |
| UHerding (entropy) | 7.1 | 41.0 | 3.8 | 20.0 | 2.0 | 211.0 | 130.1 | 0.1 |
| UHerding (BALD) | 3.9 | 39.8 | 3.1 | 20.0 | 1.0 | 217.3 | 145.8 | 0.1 |
| TypiClust | 5.5 | 40.0 | 3.8 | 20.0 | 1.7 | 216.7 | 135.9 | 0.2 |
| ProbCover | 7.2 | 42.2 | 2.7 | 20.0 | 1.0 | 266.0 | 151.9 | 0.0 |
| BADGE | 6.2 | 39.1 | 3.8 | 19.7 | 1.0 | 198.0 | 128.7 | 0.1 |

**DINO ViT-S/16, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 24.4 | 57.0 | 3.4 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 23.2 | 58.2 | 3.0 | 20.0 | 27.0 | 1498.0 | 1144.9 | 0.0 |
| Uncertainty top-B (BALD) | 24.3 | 58.3 | 2.5 | 20.0 | 19.3 | 1484.7 | 1188.3 | 0.0 |
| MaxHerding | 21.3 | 55.4 | 4.0 | 20.0 | 11.0 | 1371.0 | 1013.0 | 0.4 |
| UHerding (entropy) | 23.2 | 57.9 | 3.2 | 20.0 | 19.0 | 1408.7 | 1107.8 | 0.8 |
| UHerding (BALD) | 25.0 | 58.7 | 2.5 | 20.0 | 20.3 | 1475.0 | 1157.6 | 0.6 |
| TypiClust | 22.7 | 53.8 | 3.7 | 20.0 | 11.7 | 1826.0 | 1173.5 | 1.2 |
| ProbCover | 24.0 | 56.7 | 3.6 | 20.0 | 22.0 | 1627.0 | 1050.6 | 0.3 |
| BADGE | 24.7 | 57.2 | 3.0 | 20.0 | 23.3 | 1609.3 | 1140.2 | 0.2 |

**DINOv2 ViT-S/14, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 1.8 | 58.9 | 9.6 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| Uncertainty top-B (BALD) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.2 |
| MaxHerding | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| UHerding (entropy) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |
| UHerding (BALD) | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.3 |
| TypiClust | 3.5 | 65.6 | 9.2 | 17.0 | 0.0 | 43.3 | 33.4 | 0.2 |
| ProbCover | 0.0 | 50.6 | 4.6 | 14.0 | 0.0 | 59.0 | 29.1 | 0.3 |
| BADGE | 2.2 | 65.2 | 9.5 | 17.0 | 0.0 | 51.0 | 30.7 | 0.1 |

**DINOv2 ViT-S/14, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 24.9 | 79.5 | 5.6 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 24.4 | 79.2 | 6.8 | 19.3 | 0.7 | 162.0 | 107.8 | 0.0 |
| Uncertainty top-B (BALD) | 11.3 | 75.0 | 2.5 | 19.3 | 0.3 | 176.0 | 136.1 | 0.0 |
| MaxHerding | 28.3 | 85.4 | 5.3 | 20.0 | 3.0 | 243.0 | 146.4 | 0.2 |
| UHerding (entropy) | 33.5 | 83.8 | 6.5 | 20.0 | 3.0 | 217.3 | 134.3 | 0.5 |
| UHerding (BALD) | 26.2 | 84.4 | 4.6 | 20.0 | 2.7 | 216.3 | 145.8 | 0.4 |
| TypiClust | 29.2 | 84.5 | 6.0 | 20.0 | 2.7 | 213.7 | 149.5 | 0.4 |
| ProbCover | 12.9 | 79.4 | 2.7 | 19.0 | 0.0 | 208.0 | 142.9 | 0.1 |
| BADGE | 27.5 | 80.4 | 6.2 | 20.0 | 1.0 | 183.7 | 120.8 | 0.2 |

**DINOv2 ViT-S/14, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 53.6 | 84.7 | 1.7 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 56.1 | 86.0 | 1.7 | 20.0 | 27.3 | 1609.7 | 1124.6 | 0.0 |
| Uncertainty top-B (BALD) | 54.5 | 85.0 | 1.6 | 20.0 | 15.3 | 1581.7 | 1133.2 | 0.0 |
| MaxHerding | 53.2 | 84.4 | 1.9 | 20.0 | 19.0 | 1612.0 | 1091.0 | 1.2 |
| UHerding (entropy) | 55.0 | 85.4 | 1.6 | 20.0 | 24.7 | 1636.0 | 1129.6 | 1.3 |
| UHerding (BALD) | 54.6 | 85.0 | 1.6 | 20.0 | 20.0 | 1651.3 | 1185.5 | 1.1 |
| TypiClust | 51.7 | 84.3 | 1.7 | 20.0 | 26.7 | 1752.3 | 1179.2 | 2.1 |
| ProbCover | 54.3 | 83.9 | 1.9 | 20.0 | 23.0 | 1581.0 | 1057.4 | 1.0 |
| BADGE | 55.2 | 85.1 | 1.6 | 20.0 | 25.0 | 1593.3 | 1145.2 | 0.4 |

**DINOv2 ViT-S/14 + registers, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 1.8 | 59.5 | 9.4 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 7.1 | 73.8 | 11.0 | 18.0 | 0.0 | 56.0 | 34.1 | 0.2 |
| MaxHerding | 7.1 | 73.8 | 11.0 | 18.0 | 0.0 | 56.0 | 34.1 | 0.3 |
| UHerding (entropy) | 7.1 | 73.8 | 11.0 | 18.0 | 0.0 | 56.0 | 34.1 | 0.5 |

**DINOv2 ViT-S/14 + registers, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 21.9 | 81.6 | 5.0 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 29.5 | 83.7 | 7.5 | 20.0 | 1.0 | 165.0 | 105.8 | 0.0 |
| MaxHerding | 24.4 | 85.3 | 6.9 | 20.0 | 3.0 | 230.0 | 151.6 | 0.3 |
| UHerding (entropy) | 27.7 | 86.6 | 6.0 | 20.0 | 2.7 | 215.0 | 138.8 | 0.4 |

**DINOv2 ViT-S/14 + registers, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 53.0 | 84.5 | 1.8 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 54.3 | 85.7 | 1.7 | 20.0 | 25.0 | 1631.7 | 1158.4 | 0.0 |
| MaxHerding | 50.0 | 83.1 | 2.0 | 20.0 | 16.0 | 1603.0 | 1068.9 | 7.9 |
| UHerding (entropy) | 55.0 | 86.1 | 1.6 | 20.0 | 25.0 | 1647.0 | 1160.5 | 8.0 |

**DINOv3 ViT-S/16, |L| = 21**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 1.7 | 58.9 | 8.3 | 15.3 | 0.0 | 61.0 | 32.9 | 0.0 |
| Uncertainty top-B (entropy) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| Uncertainty top-B (BALD) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| MaxHerding | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.3 |
| UHerding (entropy) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |
| UHerding (BALD) | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.2 |
| TypiClust | 5.7 | 69.6 | 7.9 | 18.7 | 0.0 | 87.7 | 48.2 | 0.2 |
| ProbCover | 0.0 | 54.5 | 4.3 | 14.0 | 0.0 | 55.0 | 39.7 | 0.3 |
| BADGE | 2.4 | 66.3 | 9.0 | 16.0 | 0.0 | 70.0 | 38.4 | 0.1 |

**DINOv3 ViT-S/16, |L| = 84**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 20.0 | 78.9 | 5.3 | 20.0 | 1.3 | 196.7 | 134.5 | 0.0 |
| Uncertainty top-B (entropy) | 21.2 | 78.4 | 6.0 | 20.0 | 1.0 | 172.0 | 98.3 | 0.0 |
| Uncertainty top-B (BALD) | 18.0 | 79.4 | 4.2 | 20.0 | 2.0 | 206.3 | 142.2 | 0.0 |
| MaxHerding | 25.9 | 84.1 | 4.9 | 20.0 | 2.0 | 250.0 | 155.2 | 0.4 |
| UHerding (entropy) | 30.7 | 82.7 | 5.6 | 20.0 | 1.0 | 227.0 | 146.4 | 0.4 |
| UHerding (BALD) | 20.8 | 84.2 | 3.3 | 20.0 | 2.0 | 254.7 | 162.3 | 0.3 |
| TypiClust | 24.2 | 83.3 | 4.4 | 20.0 | 2.0 | 268.0 | 172.8 | 0.4 |
| ProbCover | 14.6 | 79.9 | 3.3 | 20.0 | 1.0 | 222.0 | 158.3 | 0.2 |
| BADGE | 28.6 | 81.8 | 6.3 | 20.0 | 1.3 | 196.7 | 123.7 | 0.1 |

**DINOv3 ViT-S/16, |L| = 672**

| Method | worst-5 IoU | mean class acc | ECE | classes in L | min images/class | instances in L | outline px in L (k) | selection s |
|---|---|---|---|---|---|---|---|---|
| Random | 56.5 | 85.6 | 1.7 | 20.0 | 25.3 | 1620.3 | 1124.6 | 0.0 |
| Uncertainty top-B (entropy) | 57.6 | 86.4 | 1.6 | 20.0 | 23.7 | 1647.7 | 1134.6 | 0.0 |
| Uncertainty top-B (BALD) | 56.9 | 86.0 | 1.6 | 20.0 | 21.0 | 1607.7 | 1148.5 | 0.0 |
| MaxHerding | 55.6 | 84.6 | 2.1 | 20.0 | 17.0 | 1510.0 | 1041.7 | 1.2 |
| UHerding (entropy) | 56.7 | 86.2 | 1.7 | 20.0 | 24.3 | 1663.7 | 1153.6 | 2.6 |
| UHerding (BALD) | 56.9 | 85.7 | 1.6 | 20.0 | 20.7 | 1603.3 | 1157.5 | 1.4 |
| TypiClust | 55.1 | 85.3 | 1.5 | 20.0 | 23.7 | 1785.3 | 1236.5 | 2.1 |
| ProbCover | 53.8 | 84.4 | 1.9 | 20.0 | 21.0 | 1496.0 | 1028.6 | 1.2 |
| BADGE | 56.2 | 85.8 | 1.7 | 20.0 | 27.0 | 1545.0 | 1124.8 | 0.5 |
