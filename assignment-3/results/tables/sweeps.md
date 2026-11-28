| hyperparameter     | chosen by    |   value |   val caption loss |   val find Acc@0.5 | chosen   |
|:-------------------|:-------------|--------:|-------------------:|-------------------:|:---------|
| train.lr_connector | lr_connector |  0.0003 |             2.3211 |                    |          |
| train.lr_connector | lr_connector |  0.001  |             2.2542 |                    |          |
| train.lr_connector | lr_connector |  0.003  |             2.2305 |                    | yes      |
| train.lr_lm        | lr_ft        |  0.0003 |                    |               25.8 |          |
| train.lr_lm        | lr_ft        |  0.001  |                    |               32.9 |          |
| train.lr_lm        | lr_ft        |  0.003  |                    |               39.8 | yes      |
| train.lr_lm        | lr_ft        |  0.01   |                    |                8.5 |          |
| train.lr_lm        | lr_lora      |  0.0001 |             2.1788 |                    |          |
| train.lr_lm        | lr_lora      |  0.0003 |             2.1538 |                    |          |
| train.lr_lm        | lr_lora      |  0.001  |             2.1217 |                    |          |
| train.lr_lm        | lr_lora      |  0.003  |             2.097  |                    | yes      |
