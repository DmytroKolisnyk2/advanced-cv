### ResNet-50 test AUC against UNI pseudo-labels (47 of 129 positive; 4 with a UNI score in 0.2-0.8)

| run                      |   test AUC (all 129) |   test c0 |   sens@0.5 c0 |   test c1 |   sens@0.5 c1 |   public_auc |
|:-------------------------|---------------------:|----------:|--------------:|----------:|--------------:|-------------:|
| maxmil                   |                0.615 |     0.662 |         0.217 |     0.501 |         0.208 |        0.702 |
| abmil                    |                0.817 |     0.848 |         0.696 |     0.815 |         0.417 |        0.836 |
| clam_sb                  |                0.802 |     0.865 |         0.652 |     0.813 |         0.417 |        0.797 |
| dsmil                    |                0.738 |     0.789 |         0.522 |     0.723 |         0.375 |      nan     |
| transmil                 |                0.842 |     0.844 |         0.696 |     0.856 |         0.583 |        0.863 |
| abmil_norm               |                0.908 |     0.934 |         0.783 |     0.895 |         0.625 |        0.898 |
| abmil_gstd               |                0.906 |     0.926 |         0.783 |     0.883 |         0.542 |        0.925 |
| abmil_ln                 |                0.898 |     0.917 |         0.739 |     0.866 |         0.583 |      nan     |
| ours                     |                0.891 |     0.918 |         0.783 |     0.883 |         0.708 |      nan     |
| maxmil_gstd              |                0.881 |     0.951 |         0.783 |     0.797 |         0.542 |        0.818 |
| clam_sb_gstd             |                0.901 |     0.925 |         0.783 |     0.872 |         0.583 |      nan     |
| dsmil_gstd               |                0.901 |     0.935 |         0.783 |     0.848 |         0.667 |      nan     |
| transmil_gstd            |                0.809 |     0.836 |         0.652 |     0.785 |         0.542 |      nan     |
| abmil_norm + abmil_gstd  |                0.917 |     0.939 |       nan     |     0.901 |       nan     |        0.952 |
| maxmil_gstd + abmil_norm |                0.903 |     0.959 |       nan     |     0.85  |       nan     |        0.889 |

Agreement with the public AUC over 9 ResNet-50 submissions: Spearman 0.93, Pearson 0.91.
