### Candidate submissions (rank average of the runs)

| encoder   | runs                                                 |   CV AUC (OOF) |   LOCO test c0 |   LOCO test c1 |
|:----------|:-----------------------------------------------------|---------------:|---------------:|---------------:|
| uni       | maxmil                                               |          0.994 |          0.993 |          1     |
| uni       | abmil                                                |          0.99  |          0.981 |          1     |
| uni       | maxmil + abmil                                       |          0.992 |          0.989 |          1     |
| uni       | maxmil + abmil + clam_sb                             |          0.992 |          0.987 |          1     |
| uni       | maxmil + abmil_gstd                                  |          0.992 |          0.993 |          1     |
| uni       | maxmil + ours                                        |          0.994 |          0.992 |          1     |
| uni       | maxmil + transmil + asmil + abmil                    |          0.993 |          0.942 |          0.996 |
| resnet50  | abmil_norm                                           |          0.928 |          0.856 |          0.844 |
| resnet50  | abmil_gstd                                           |          0.922 |          0.859 |          0.851 |
| resnet50  | abmil_ln                                             |          0.918 |          0.795 |          0.825 |
| resnet50  | abmil_norm + abmil_gstd                              |          0.936 |          0.869 |          0.882 |
| resnet50  | abmil_norm + abmil_gstd + abmil_ln                   |          0.938 |          0.856 |          0.866 |
| resnet50  | abmil_norm + abmil_gstd + abmil_ln + ours            |          0.932 |          0.87  |          0.872 |
| resnet50  | transmil_gstd                                        |          0.896 |          0.58  |          0.725 |
| resnet50  | abmil_gstd + transmil_gstd                           |          0.928 |          0.754 |          0.821 |
| resnet50  | abmil_norm + abmil_gstd + transmil_gstd              |          0.94  |          0.817 |          0.863 |
| resnet50  | abmil_norm + abmil_gstd + abmil_ln + transmil_gstd   |          0.94  |          0.821 |          0.855 |
| resnet50  | transmil                                             |          0.922 |          0.695 |          0.832 |
| resnet50  | maxmil_gstd                                          |          0.948 |          0.89  |          0.911 |
| resnet50  | clam_sb_gstd                                         |          0.919 |          0.856 |          0.861 |
| resnet50  | maxmil_gstd + abmil_gstd                             |          0.94  |          0.886 |          0.893 |
| resnet50  | maxmil_gstd + abmil_norm                             |          0.951 |          0.889 |          0.916 |
| resnet50  | maxmil_gstd + abmil_norm + abmil_gstd                |          0.946 |          0.886 |          0.908 |
| resnet50  | maxmil_gstd + clam_sb_gstd                           |          0.941 |          0.884 |          0.895 |
| resnet50  | maxmil_gstd + abmil_norm + abmil_gstd + clam_sb_gstd |          0.94  |          0.881 |          0.896 |