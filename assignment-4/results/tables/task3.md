### Ablation

| encoder   | variant      | CV AUC        | fold_std   | d_vs_abmil   | w/t/l_vs_abmil   | d_vs_full   | pr_auc   | spec@sens95   | brier   | auc_c0   | time/fold (s)   |
|:----------|:-------------|:--------------|:-----------|:-------------|:-----------------|:------------|:---------|:--------------|:--------|:---------|:----------------|
| resnet50  | ABMIL (base) | 0.884 ± 0.005 | 0.052      |              |                  |             | 0.876    | 0.138         | 0.124   | 0.838    | 34              |
| uni       | ABMIL (base) | 0.991 ± 0.002 | 0.013      |              |                  |             | 0.985    | 0.996         | 0.015   | 0.978    | 33              |

### Paired comparisons (Δ = first − second; ± is the standard error over pairs)

| encoder   | comparison       | Δ AUC (15 seed×fold pairs)   | fold std   | Δ beyond fold std   | w/t/l   | Wilcoxon p   | OOF Δ [95% bootstrap CI]   |
|:----------|:-----------------|:-----------------------------|:-----------|:--------------------|:--------|:-------------|:---------------------------|
| resnet50  | transmil − asmil | +0.2832 ± 0.0276             | 0.0541     | yes                 | 15/0/0  | 0.000        | +0.3472 [+0.2694, +0.4279] |
| uni       | maxmil − asmil   | +0.0022 ± 0.0018             | 0.0089     | no                  | 11/3/1  | 0.033        | +0.0056 [-0.0012, +0.0182] |

### ASMIL diagnostics

| encoder   | run                 | CV AUC        | fold std   | brier   | time/fold (s)   |
|:----------|:--------------------|:--------------|:-----------|:--------|:----------------|
| resnet50  | abmil               | 0.884 ± 0.005 | 0.052      | 0.124   | 34              |
| resnet50  | asmil               | 0.611 ± 0.008 | 0.074      | 0.266   | 215             |
| resnet50  | asmil_no_kd         | 0.610 ± 0.005 | 0.075      | 0.264   | 1530            |
| uni       | abmil               | 0.991 ± 0.002 | 0.013      | 0.015   | 33              |
| uni       | asmil               | 0.993 ± 0.002 | 0.007      | 0.027   | 213             |
| uni       | asmil_frozen_anchor | 0.994 ± 0.001 | 0.007      | 0.032   | 1681            |
| uni       | asmil_no_kd         | 0.995 ± 0.002 | 0.008      | 0.029   | 1637            |