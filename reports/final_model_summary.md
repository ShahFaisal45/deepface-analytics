# Final Model Summary

The five models below were trained and evaluated independently on different
datasets. Metrics must not be interpreted as results from one common test set.

| Task | Selected checkpoint | Preprocessing | Held-out result |
|---|---|---|---|
| Emotion | `models/checkpoints/emotion/resnet18_transfer_best.pt` | Grayscale, repeated to 3 channels, 96×96, ImageNet normalization | Accuracy 0.4800; macro-F1 0.4050 |
| Estimated age | `models/checkpoints/age_gender/age_resnet18_best.pt` | RGB 96×96, ImageNet normalization | MAE 7.981 years; RMSE 11.077; R² 0.6890 |
| Dataset gender label | `models/checkpoints/age_gender/gender_resnet18_best.pt` | RGB 96×96, ImageNet normalization | Accuracy 0.8691; F1 0.8641; ROC-AUC 0.9471 |
| Mask | `models/checkpoints/mask/mask_resnet18_best.pt` | RGB 96×96, ImageNet normalization | Accuracy 0.9788; F1 0.9786; ROC-AUC 0.9972 |
| Eyeglasses | `models/checkpoints/glasses/glasses_resnet18_subset_best.pt` | RGB 64×64, ImageNet normalization; threshold 0.870 | Accuracy 0.9417; glasses F1 0.5350; ROC-AUC 0.9123; PR-AUC 0.5705 |

## Interpretation

- Age is an estimate and has substantial individual error.
- Emotion describes visible expression patterns, not verified internal emotion.
- Gender output reproduces the binary labels supplied by UTKFace and is not
  verified gender identity.
- The CelebA eyeglasses model was trained on the documented balanced
  10,000-image subset, with complete retained official validation and test sets.
- Every classification task exposes raw softmax probabilities; low confidence
  is a warning rather than suppression of the prediction.

