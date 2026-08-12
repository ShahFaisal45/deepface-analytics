# UTKFace Age and Gender Model Comparison

## Gender

| experiment | task | architecture | best_validation_metric | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | training_seconds | test_mae | test_rmse | test_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gender_baseline | gender | baseline | 0.7749 | 0.7430 | 0.6711 | 0.9047 | 0.7706 | 0.8661 | 738.6705 | nan | nan | nan |
| gender_resnet18 | gender | resnet18 | 0.8693 | 0.8691 | 0.8560 | 0.8724 | 0.8641 | 0.9471 | 1108.1180 | nan | nan | nan |

## Age

| experiment | task | architecture | best_validation_metric | test_accuracy | test_precision | test_recall | test_f1 | test_roc_auc | training_seconds | test_mae | test_rmse | test_r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age_baseline | age | baseline | 11.8064 | nan | nan | nan | nan | nan | 755.9780 | 11.7196 | 15.7203 | 0.3737 |
| age_resnet18 | age | resnet18 | 7.8782 | nan | nan | nan | nan | nan | 1244.2121 | 7.9814 | 11.0775 | 0.6890 |
