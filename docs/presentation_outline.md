# DeepFace Analytics — Presentation Outline

The structure below contains 15 slides and is designed for a 10–15 minute
academic presentation.

## Slide 1 — DeepFace Analytics

**Key points**

- Multi-task facial attribute analysis with PyTorch
- Emotion, exact age, dataset gender label, mask, and eyeglasses
- Complete pipeline from raw archives to Streamlit

**Recommended figure:** Project title plus
`reports/inference/cli_smoke_annotated.png`.

**Speaker notes:** Introduce the project as five independently trained tasks
integrated at inference, not one common-dataset multi-output model.

## Slide 2 — Problem Statement

**Key points**

- Facial tasks share an input modality but differ in labels and evaluation
- Downloaded datasets may contain corruption, imbalance, and leakage
- A model demo without data validation can report misleading performance

**Recommended figure:** Compact pipeline from raw data to evaluated model.

**Speaker notes:** Emphasize that the central research problem includes data
quality and scientific evaluation, not only neural-network construction.

## Slide 3 — Objectives and Research Questions

**Key points**

- Build reproducible task-specific data pipelines
- Compare baseline CNNs, residual learning, and transfer learning
- Prevent duplicate leakage
- Evaluate imbalance-aware metrics
- Explain and integrate selected models responsibly

**Recommended figure:** Objective icons or a five-task wheel.

**Speaker notes:** Mention the questions about transfer learning, imbalance,
leakage, and preserving task-specific preprocessing.

## Slide 4 — Five Prediction Tasks

**Key points**

- Seven-class appearance-based emotion
- Exact-age regression
- Binary UTKFace source label
- Binary mask status
- Binary eyeglasses status

**Recommended figure:** Five output cards from the Streamlit interface.

**Speaker notes:** State the careful terminology: estimated age,
appearance-based emotion, and dataset gender class.

## Slide 5 — Datasets

**Key points**

- FER2013: 35,293 retained samples
- UTKFace: 23,314 retained samples
- Mask: 7,246 retained samples
- CelebA: 202,468 retained samples
- Separate test partitions and non-comparable metrics

**Recommended figure:** Four representative grids:
`fer2013/sample_images.png`, `utkface/sample_images.png`,
`mask/representative_samples.png`, `glasses/representative_samples.png`.

**Speaker notes:** Explain why the datasets were not merged and why every task
keeps its own semantics.

## Slide 6 — Data Validation and Leakage Prevention

**Key points**

- CRC and safe ZIP extraction
- Corrupt/malformed detection
- Annotation-to-image matching
- SHA-256 exact duplicates
- Zero remaining cross-split duplicate leakage

**Recommended figure:** `reports/figures/fer2013/duplicate_analysis.png`.

**Speaker notes:** Cite 557 FER2013 and 37 CelebA duplicate groups that crossed
official partitions before cleaning.

## Slide 7 — EDA, Preprocessing, and Augmentation

**Key points**

- Class/split distributions and pixel/image statistics
- Training-only augmentation
- Grayscale FER2013 versus RGB tasks
- ImageNet normalization for transfer learning
- CelebA imbalance of 14.465:1

**Recommended figure:** `reports/figures/glasses/class_percentages.png`.

**Speaker notes:** Connect EDA evidence to weighted loss, balanced sampling, and
metric choices.

## Slide 8 — Model Architectures

**Key points**

- Small CNN baseline: Conv–BN–ReLU–Pool–Dropout
- Custom residual emotion CNN
- ImageNet-pretrained ResNet-18
- Task-specific heads: seven logits, two logits, or scalar age

**Recommended figure:** A baseline-vs-residual-vs-transfer architecture sketch.

**Speaker notes:** Explain why a baseline is essential and how residual
shortcuts and transfer learning differ.

## Slide 9 — Training Methodology

**Key points**

- Seed 42 and deterministic settings
- Frozen head stage, then `layer4` fine-tuning
- AdamW, scheduling, early stopping
- Validation-based checkpoint selection
- Test evaluated once after selection

**Recommended figure:** `reports/figures/emotion/resnet18_transfer_loss.png`.

**Speaker notes:** Stress that no test result was used for model or threshold
selection.

## Slide 10 — Emotion Results

**Key points**

- ResNet-18 accuracy 0.4800
- Macro-F1 0.4050
- Strong class variation
- Happy F1 substantially above rare Disgust F1

**Recommended figure:**
`reports/figures/emotion/resnet18_transfer_confusion_matrix_normalized.png`.

**Speaker notes:** Treat the modest result honestly and connect it to
resolution, imbalance, and label ambiguity.

## Slide 11 — Age and Gender-Label Results

**Key points**

- Age: MAE 7.981, RMSE 11.077, R² 0.6890
- Gender label: accuracy 0.8691, F1 0.8641, ROC-AUC 0.9471
- ResNet-18 improved both baselines

**Recommended figure:** Side-by-side
`age_resnet18_predictions.png` and `gender_resnet18_confusion_matrix.png`.

**Speaker notes:** Remind the audience that age has individual error and
gender output reproduces binary dataset labels.

## Slide 12 — Mask and Eyeglasses Results

**Key points**

- Mask: accuracy 0.9788, F1 0.9786, ROC-AUC 0.9972
- Glasses at 0.870: accuracy 0.9417, F1 0.5350
- Glasses ROC-AUC 0.9123 and PR-AUC 0.5705
- Balanced 10,000-image glasses training subset

**Recommended figure:** Mask and glasses confusion matrices side by side.

**Speaker notes:** Explain why glasses accuracy appears high despite moderate
positive F1 and why PR-AUC matters.

## Slide 13 — Grad-CAM Explainability

**Key points**

- Gradients weight final convolutional feature maps
- Qualitative regional evidence
- Emotion, mask, gender-label, and glasses examples
- Not proof of causality or fairness

**Recommended figure:** `mask_resnet18_gradcam_with_mask.png` and
`glasses_resnet18_subset_gradcam_glasses.png`.

**Speaker notes:** Discuss plausible eye/lower-face focus and the limits of
post-hoc explanations.

## Slide 14 — Final Application

**Key points**

- MTCNN multi-face detection and alignment
- Five cached ResNet-18 models
- Task-specific transforms
- Streamlit upload and camera capture
- Annotated download and CLI JSON

**Recommended figure:** Mermaid diagram from
`docs/system_architecture.md` plus an application screenshot.

**Speaker notes:** Walk from input image through five branches to structured
output. Mention that a still-image workflow was chosen over unstable video.

## Slide 15 — Limitations, Ethics, and Conclusion

**Key points**

- Dataset and domain bias
- Age and emotion uncertainty
- Binary source-label limitation
- No identity recognition
- Not for high-stakes decisions
- Complete, reproducible, evidence-backed submission

**Recommended figure:** Final results table with a responsible-use banner.

**Speaker notes:** End with the main contribution: a coherent pipeline linking
data quality, experiments, explainability, and deployment. State that metrics
from different datasets are not directly comparable.

