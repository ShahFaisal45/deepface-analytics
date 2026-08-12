# Face Mask Model Comparison

Models were selected only by validation F1. Each selected checkpoint was then
evaluated once on the untouched test split.

| experiment_name | architecture | best_validation_f1 | best_validation_epoch | training_duration_seconds | accuracy | precision | recall | f1 | balanced_accuracy | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| mask_resnet18 | resnet18 | 0.9869 | 7 | 1672.0207 | 0.9788 | 0.9617 | 0.9962 | 0.9786 | 0.9793 | 0.9972 |
| mask_baseline | baseline | 0.9272 | 7 | 1046.0279 | 0.9098 | 0.9217 | 0.8904 | 0.9058 | 0.9093 | 0.9689 |

The transfer-learning experiment used official ImageNet-pretrained ResNet-18
weights, trained its classification head first, then fine-tuned `layer4` at a
lower learning rate. See the experiment history JSON files for every epoch.
