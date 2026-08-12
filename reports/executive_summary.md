# DeepFace Analytics — Executive Summary

## Project

DeepFace Analytics is a complete PyTorch deep-learning project for five
face-image tasks:

1. appearance-based emotion classification;
2. exact-age estimation;
3. reproduction of the UTKFace binary gender source label;
4. face-mask classification;
5. eyeglasses classification.

The work goes beyond a demonstration interface. It includes four independent
data pipelines, exhaustive integrity checks, EDA, duplicate-leakage prevention,
training-only augmentation, baseline CNNs, a custom residual CNN, ResNet-18
transfer learning, early stopping, validation-based checkpoint selection,
task-specific evaluation, Grad-CAM, command-line inference, and a polished
Streamlit application.

## Method

The datasets were not merged into a fictitious common task. FER2013 was used
for expression, UTKFace for age and its binary source label, a binary face-mask
archive for mask classification, and CelebA for `Eyeglasses`. Each dataset
retained its own labels, split policy, preprocessing, loss, metrics, and model
selection.

Exact SHA-256 duplicate detection was applied before generated splits or across
official partitions. FER2013 had 557 duplicate groups originally spanning
partitions; CelebA had 37. Deterministic exclusions reduced remaining exact
duplicate leakage to zero. No augmentation was applied to validation or test.

Small conventional CNNs established academic baselines. The emotion module
also included a custom residual CNN. ImageNet-pretrained ResNet-18 models were
trained by first freezing the backbone and then fine-tuning the final residual
block at a lower learning rate. Checkpoints were selected on validation data,
never test results.

## Verified Results

| Task | Dataset | Selected-model result |
|---|---|---|
| Emotion | FER2013 | Accuracy **0.4800**; macro-F1 **0.4050** |
| Age | UTKFace | MAE **7.981 years**; RMSE **11.077**; R² **0.6890** |
| Dataset gender label | UTKFace | Accuracy **0.8691**; F1 **0.8641**; ROC-AUC **0.9471** |
| Mask | Face Mask Dataset | Accuracy **0.9788**; F1 **0.9786**; ROC-AUC **0.9972** |
| Eyeglasses, threshold 0.870 | CelebA | Accuracy **0.9417**; positive F1 **0.5350**; ROC-AUC **0.9123**; PR-AUC **0.5705** |

These metrics come from different datasets and held-out test partitions. They
are **not directly comparable**.

The emotion result exposes the difficulty of low-resolution, ambiguous
expression labels. Age ResNet-18 reduced MAE from the baseline’s 11.720 years
to 7.981. Mask ResNet-18 produced the clearest transfer-learning gain, reaching
0.9786 F1. Eyeglasses remained difficult because positives were rare. Its
training partition had a 14.465:1 imbalance, so experiments used a documented
seed-42 subset of 5,000 positive and 5,000 negative training images while
retaining complete validation and test partitions. A threshold of 0.870 was
chosen on validation only.

## Final Application

The final inference service:

- loads all five selected checkpoints once;
- selects CPU or CUDA automatically;
- uses MTCNN for multi-face detection and landmark alignment;
- rejects invalid or very small faces;
- preserves task-specific input size and color processing;
- runs under `torch.inference_mode()`;
- returns structured boxes, confidence, labels, estimated age, and raw
  probabilities.

The Streamlit application supports uploaded images and still-frame camera
capture, annotated downloadable output, one card per face, raw probabilities,
model metrics, and responsible-use guidance. The CLI saves the same structured
predictions to JSON. A real local image smoke test successfully exercised
MTCNN and all five checkpoints.

## Explainability

Grad-CAM visualizations were generated for supported selected CNNs. Emotion,
mask, gender-label, and eyeglasses examples provide a qualitative indication
of influential regions. Grad-CAM is presented as a debugging and inspection
tool, not proof of causality, correctness, or fairness.

## Academic Contribution

The strongest aspect of the project is the evidence chain from raw archive to
final prediction:

```text
archive validation → cleaning and deduplication → EDA → reproducible splits
→ baseline experiments → transfer learning → validation selection
→ untouched-test evaluation → Grad-CAM → shared inference application
```

Every headline number is supported by persisted JSON/CSV artifacts. The final
test suite contains 33 passing tests, and compile, import, CLI, Streamlit, and
dependency checks pass.

## Limitations and Responsible Use

Age is an estimate with material individual error. Expression categories
describe visible appearance and do not reveal a person's internal mental
state. UTKFace gender is a binary dataset source label, not verified identity.
Dataset bias, lighting, pose, occlusion, and domain shift can change error
rates. The system performs no identity recognition and must not be used for
medical, hiring, surveillance, policing, access-control, or other high-stakes
decisions.

## Submission Artifacts

- Full report: [`reports/final_report.md`](final_report.md)
- Model summary: [`reports/final_model_summary.md`](final_model_summary.md)
- Architecture: [`docs/system_architecture.md`](../docs/system_architecture.md)
- Presentation plan: [`docs/presentation_outline.md`](../docs/presentation_outline.md)
- Live-demo script: [`docs/demo_script.md`](../docs/demo_script.md)
- Submission checklist: [`docs/submission_checklist.md`](../docs/submission_checklist.md)

