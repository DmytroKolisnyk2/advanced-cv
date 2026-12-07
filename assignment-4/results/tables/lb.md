| submission          | runs                                              | CV AUC (OOF, as submitted)   | CV AUC (fold mean)   | public AUC   | private AUC   |
|:--------------------|:--------------------------------------------------|:-----------------------------|:---------------------|:-------------|:--------------|
| uni_maxmil          | uni/maxmil                                        | 0.994                        | 0.996                | 1.000        |               |
| uni_ens4            | uni/maxmil + uni/transmil + uni/asmil + uni/abmil | 0.993                        | 0.994                | 1.000        |               |
| uni_transmil        | uni/transmil                                      | 0.993                        | 0.994                | 1.000        |               |
| uni_abmil           | uni/abmil                                         | 0.990                        | 0.991                | 1.000        |               |
| r50_ens_maxmil_norm | resnet50/maxmil_gstd + resnet50/abmil_norm        | 0.951                        | 0.929                | 0.889        |               |
| r50_maxmil_gstd     | resnet50/maxmil_gstd                              | 0.948                        | 0.935                | 0.818        |               |
| r50_ens_norm_gstd   | resnet50/abmil_norm + resnet50/abmil_gstd         | 0.936                        | 0.924                | 0.952        |               |
| r50_abmil_norm      | resnet50/abmil_norm                               | 0.928                        | 0.924                | 0.898        |               |
| r50_transmil        | resnet50/transmil                                 | 0.922                        | 0.894                | 0.863        |               |
| r50_abmil_gstd      | resnet50/abmil_gstd                               | 0.922                        | 0.925                | 0.925        |               |
| r50_abmil           | resnet50/abmil                                    | 0.857                        | 0.884                | 0.836        |               |
| r50_clam_sb         | resnet50/clam_sb                                  | 0.852                        | 0.871                | 0.797        |               |
| uni_meanpool_lr     | uni/meanpool_lr                                   | 0.797                        | 0.801                | 0.800        |               |
| r50_maxmil          | resnet50/maxmil                                   | 0.653                        | 0.657                | 0.702        |               |

CV vs public over 14 submissions: Pearson 0.88, Spearman 0.86; over the 10 submissions below 1.000: Spearman 0.65. Mean public − CV for those: -0.029.