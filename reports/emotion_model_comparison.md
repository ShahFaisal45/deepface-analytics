# FER2013 Emotion Model Comparison

| experiment | architecture | augmentation | best_validation_epoch | best_validation_macro_f1 | test_accuracy | test_balanced_accuracy | test_macro_f1 | test_weighted_f1 | training_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18_transfer | resnet18 | True | 2 | 0.4081 | 0.4800 | 0.4374 | 0.4050 | 0.4648 | 1755.4412 |
| baseline_no_augmentation | baseline | False | 4 | 0.4043 | 0.4730 | 0.4805 | 0.4019 | 0.4627 | 779.8372 |
| baseline_augmentation | baseline | True | 4 | 0.3483 | 0.4116 | 0.4016 | 0.3448 | 0.4032 | 903.4173 |
| residual_emotion | residual | True | 2 | 0.2210 | 0.2626 | 0.3069 | 0.2324 | 0.2697 | 2200.3544 |

Best model selected by validation macro F1: **resnet18_transfer**.

Grad-CAM: `reports\figures\emotion\resnet18_transfer_gradcam.png`
