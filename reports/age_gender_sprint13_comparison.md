# Sprint 13 — Robust Age and Gender Experiments

## Decision

No Sprint 13 candidate improved the existing selected model on the required
full held-out test metrics. The application therefore retains the original
age and gender checkpoints. New checkpoints are preserved separately under
`models/checkpoints/age_gender_sprint13/`.

## Data audit

The original persisted UTKFace split is unchanged. All source images are
already aligned 200×200 crops; MTCNN is used only during final application
inference. Training counts were:

| Age group | Train | Validation | Test |
|---|---:|---:|---:|
| 0–5 | 1,653 | 345 | 352 |
| 6–12 | 714 | 157 | 163 |
| 13–19 | 814 | 179 | 167 |
| 20–39 | 8,169 | 1,751 | 1,751 |
| 40–59 | 3,126 | 669 | 671 |
| 60+ | 1,843 | 396 | 394 |

Gender source-label counts were 8,527/7,792 in training, 1,828/1,669 in
validation, and 1,829/1,669 in test for labels 0/1.

## Changes evaluated

- inverse-age-group `WeightedRandomSampler`;
- flip, mild affine, brightness/contrast, Gaussian blur, random erasing, and
  simulated eye-band occlusion on training only;
- ResNet-18 and EfficientNet-B0;
- Smooth L1 direct regression and ordinal threshold classification with
  expected-age decoding;
- inverse-frequency gender loss;
- validation-fitted temperature scaling;
- validation-selected uncertainty thresholds;
- full, child (0–12), teen (13–19), adult (20+), and deterministic synthetic
  eye-occlusion evaluations.

The synthetic occlusion view is an auxiliary robustness stress test, not a
naturally labelled sunglasses subset and not a selection set.

## Age results

| Model | Mode | Val MAE | Test MAE | RMSE | R² | Child MAE | Adult MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Existing ResNet-18 | Smooth L1 | 7.878 | **7.981** | **11.077** | **0.6890** | not previously reported | not previously reported |
| Robust ResNet-18 | Smooth L1 | 9.941 | 10.229 | 13.705 | 0.5240 | **3.734** | 11.593 |
| Robust ResNet-18 | Ordinal | 8.897 | 9.221 | 12.405 | 0.6100 | 4.130 | 10.194 |
| EfficientNet-B0 | Ordinal | 9.959 | 9.781 | 13.021 | 0.5703 | 7.492 | 10.253 |

Equal age-group sampling materially improved child MAE for the ResNet
candidates but shifted the learned prior enough to harm the natural-distribution
full test result, especially adults. This is a subgroup/full-population
trade-off, not an overall improvement.

## Gender results

| Model | Val F1 | Accuracy | F1 | ROC-AUC | Child accuracy | Adult accuracy | Temperature | Uncertainty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing ResNet-18 | **0.8693** | **0.8691** | **0.8641** | **0.9471** | not previously reported | not previously reported | 1.0 | 0.60 existing warning |
| Robust ResNet-18 | 0.8456 | 0.8539 | 0.8369 | 0.9355 | 0.6699 | 0.8853 | 1.3078 | 0.63 |
| EfficientNet-B0 | 0.7913 | 0.7876 | 0.7837 | 0.8723 | 0.6641 | 0.8097 | 0.8640 | 0.73 |

The validation-calibrated thresholds are documented but are not integrated
because their underlying classifiers failed the replacement gate.

## Interpretation

The reported child photograph remains a difficult out-of-domain case: a small
face, sunglasses, blur, and a full-body outdoor composition differ from
UTKFace’s aligned face crops. Robust augmentation alone did not close this
train/inference domain gap. A future experiment should use a development-only
external robustness set, tempered rather than fully equal age sampling,
longer validation-controlled training, face-crop quality gates, and possibly
age-specialist mixture models. None of those changes should be selected using
the untouched UTKFace test set.

## Artifact provenance

Exact JSON histories, calibration values, subgroup metrics, and synthetic
occlusion metrics are under `reports/metrics/age_gender_sprint13/`. The
original metrics and checkpoints remain unchanged.
