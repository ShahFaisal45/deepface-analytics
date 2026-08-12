# Project guide

## Pipeline

1. Download the selected public datasets under their respective license terms.
2. Convert source annotations to the single CSV format documented in `data/README.md`.
3. Detect and crop faces with `FacePreprocessor`.
4. Inspect class balance and sample images in an EDA notebook.
5. Train `custom_cnn` as the from-scratch model.
6. Train `resnet18`, `resnet50`, or `efficientnet_v2_s` for transfer learning.
7. Tune the selected candidates with `scripts/tune.py`.
8. Evaluate the untouched test split with `scripts/evaluate.py`.
9. Use `GradCAM` on correct and incorrect examples for each task.
10. Demonstrate the selected ResNet-18 checkpoint through Streamlit.

## Recommended experiments

Compare the custom CNN against ResNet-18 and EfficientNetV2-S using the same
splits. Report macro-F1 for classification tasks and MAE for age. Include
confusion matrices, per-class results, learning curves, parameter counts, and
inference time. Repeat final experiments with at least three random seeds.

For ablation studies compare alignment, augmentation, and multi-task training
against independent task models. Grad-CAM should be generated separately for
emotion, age, gender label, mask, and eyeglasses.

