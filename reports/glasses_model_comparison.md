# Eyeglasses Model Comparison

Both models used the documented seed-42 subset, were selected by validation positive-class F1 at the default threshold, and were evaluated once on the complete untouched official test partition. Reported operating thresholds were selected on validation only.

| experiment | architecture | best_validation_epoch | best_validation_f1 | threshold | duration_seconds | accuracy | balanced_accuracy | precision | recall | f1 | macro_f1 | weighted_f1 | roc_auc | pr_auc | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glasses_baseline_subset | baseline | 5 | 0.4547 | 0.7300 | 1353.5797 | 0.9386 | 0.7399 | 0.5255 | 0.5116 | 0.5185 | 0.7429 | 0.9382 | 0.9074 | 0.5388 | 0.9681 |
| glasses_resnet18_subset | resnet18 | 4 | 0.3754 | 0.8700 | 38167.3561 | 0.9417 | 0.7451 | 0.5515 | 0.5194 | 0.5350 | 0.7519 | 0.9409 | 0.9123 | 0.5705 | 0.9708 |