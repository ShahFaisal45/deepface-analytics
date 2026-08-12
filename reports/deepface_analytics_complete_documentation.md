# DeepFace Analytics
## Multi-Task Facial Attribute Recognition Using Deep Learning

**Comprehensive Technical Project Documentation**  
**Programme:** University Deep Learning Final Project  
**Framework:** PyTorch  
**Author:** *[Student name]*  
**Student ID:** *[Student ID]*  
**Supervisor:** *[Supervisor name]*  
**University:** *[University name]*  
**Submission date:** July 2026

> **Scope and evidence statement.** This document describes the repository as
> implemented and evaluated. Numerical claims were checked against the saved
> JSON, CSV, Markdown, configuration, and source artifacts. Metrics from
> FER2013, UTKFace, the face-mask dataset, and CelebA use different labels and
> held-out populations and are **not directly comparable**.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction](#2-introduction)
3. [Problem Statement](#3-problem-statement)
4. [Motivation](#4-motivation)
5. [Research Objectives and Questions](#5-research-objectives-and-questions)
6. [Scope and Contributions](#6-scope-and-contributions)
7. [Theoretical Background and Related Work](#7-theoretical-background-and-related-work)
8. [System Requirements](#8-system-requirements)
9. [Repository and Software Architecture](#9-repository-and-software-architecture)
10. [Datasets](#10-datasets)
11. [Data Integrity, Cleaning, and Leakage Control](#11-data-integrity-cleaning-and-leakage-control)
12. [Exploratory Data Analysis](#12-exploratory-data-analysis)
13. [Preprocessing and Augmentation](#13-preprocessing-and-augmentation)
14. [Model Architectures](#14-model-architectures)
15. [Training Methodology](#15-training-methodology)
16. [Evaluation Methodology](#16-evaluation-methodology)
17. [Emotion Recognition Experiments](#17-emotion-recognition-experiments)
18. [Age and Gender Experiments](#18-age-and-gender-experiments)
19. [Face-Mask Experiments](#19-face-mask-experiments)
20. [Eyeglasses Experiments](#20-eyeglasses-experiments)
21. [Consolidated Results and Discussion](#21-consolidated-results-and-discussion)
22. [Explainable AI with Grad-CAM](#22-explainable-ai-with-grad-cam)
23. [Integrated Inference Architecture](#23-integrated-inference-architecture)
24. [Streamlit and Command-Line Applications](#24-streamlit-and-command-line-applications)
25. [Testing, Reproducibility, Ethics, and Limitations](#25-testing-reproducibility-ethics-and-limitations)
26. [Conclusion and Future Work](#26-conclusion-and-future-work)
27. [References](#references)
28. [Appendices](#appendices)

---

## 1. Executive Summary

DeepFace Analytics is a modular facial-image analysis project that detects and
aligns one or more faces and then runs five independently trained tasks:
seven-class facial-expression recognition, exact-age regression, binary
UTKFace gender-label classification, face-mask classification, and eyeglasses
classification. It is an academic experimental system, not an identity,
surveillance, or decision-making product.

The main methodological decision was to avoid pretending that the four source
datasets form one coherent multi-task training corpus. Each dataset has
different subjects, labels, acquisition conditions, class prevalence, and
licensing context. Consequently, every task has its own validation pipeline,
preprocessing, models, loss, checkpoint-selection rule, and untouched test
evaluation. The final application shares face detection and alignment, but not
training labels or task probabilities.

Four conventional CNN baselines, a custom residual emotion CNN, and
ImageNet-pretrained ResNet-18 variants were implemented. Transfer learning
used a frozen-backbone phase followed by lower-learning-rate fine-tuning of
`layer4`. The selected results were:

**Table 1. Selected held-out test results.**

| Task and dataset | Selected model | Principal metrics |
|---|---|---|
| Emotion, FER2013 | ResNet-18 | Accuracy 0.4800; macro-F1 0.4050 |
| Gender source label, UTKFace | ResNet-18 | Accuracy 0.8691; F1 0.8641; ROC-AUC 0.9471 |
| Exact age, UTKFace | ResNet-18 | MAE 7.981 years; RMSE 11.077; R² 0.6890 |
| Mask, face-mask dataset | ResNet-18 | Accuracy 0.9788; F1 0.9786; ROC-AUC 0.9972 |
| Eyeglasses, CelebA, threshold 0.870 | ResNet-18 subset experiment | Accuracy 0.9417; positive F1 0.5350; ROC-AUC 0.9123; PR-AUC 0.5705 |

Exact SHA-256 duplicate detection and deterministic exclusion removed measured
cross-split leakage. Validation data alone selected checkpoints and the
eyeglasses threshold; test data was reserved for one final evaluation.
Grad-CAM provides qualitative localization evidence. A shared PyTorch
inference service, Streamlit interface, and CLI complete the system.

## 2. Introduction

A face crop contains several visible signals, but those signals represent
different learning problems. Expression categories describe appearance under
an imperfect annotation scheme; age is continuous and uncertain; the binary
gender field reproduces a dataset-provided label; masks and eyeglasses are
visible-object attributes. Treating all five outputs as equally objective
would be technically and ethically misleading.

This project therefore treats “multi-task” as integrated multi-model
inference. Independent models consume a common aligned face but preserve their
own semantics. The repository covers the complete learning lifecycle:
archive inspection, validation, EDA, cleaning, reproducible splitting,
augmentation, baseline construction, transfer learning, evaluation,
explainability, and deployment.

The project was developed for CPU-capable Windows hardware. Conservative
image sizes and batch settings made experiments feasible while retaining
scientific controls. The result is intentionally understandable to students
and professors: explicit YAML experiment configurations, focused Python
modules, saved histories, readable reports, and reproducible commands.

## 3. Problem Statement

The technical problem is to estimate five attributes for every reliably
detected face in a still image while preventing common sources of invalid
evidence:

1. corrupted or incorrectly labelled input data;
2. exact duplicate leakage between train, validation, and test;
3. augmentation contaminating validation or test data;
4. hyperparameter or threshold tuning on test outcomes;
5. misleading accuracy under strong class imbalance;
6. incompatible preprocessing between training and inference; and
7. unjustified interpretation of demographic or affective outputs.

The learning functions can be expressed as

\[
\hat y_e=f_e(x),\quad \hat a=f_a(x),\quad
\hat y_g=f_g(x),\quad \hat y_m=f_m(x),\quad \hat y_{gl}=f_{gl}(x),
\]

where \(x\) is an aligned face crop, \(f_e\) outputs seven emotion logits,
\(f_a\) a bounded age estimate, and the remaining functions two logits. The
functions share an inference input, not learned parameters.

## 4. Motivation

Publication-quality coursework should demonstrate more than a high headline
accuracy. Real dataset archives contain duplicates, malformed entries,
imbalanced labels, and ambiguous examples. A result is only meaningful when
its preparation, model selection, and evaluation are auditable.

The project also tests a practical hypothesis: a compact ImageNet-pretrained
backbone can outperform a small randomly initialized CNN under limited
training time. The baseline experiments make that claim testable. Finally,
the integrated application demonstrates how five heterogeneous models can be
served without erasing their different assumptions.

## 5. Research Objectives and Questions

The objectives were to:

1. create reliable pipelines for FER2013, UTKFace, a face-mask dataset, and
   CelebA;
2. measure and remove exact duplicate leakage;
3. compare conventional CNNs, a custom residual CNN, and ResNet-18;
4. use task-appropriate imbalance handling and evaluation;
5. enforce validation-only selection;
6. provide Grad-CAM explanations for selected classifiers; and
7. deliver a multi-face Streamlit and CLI demonstration.

The resulting research questions are:

- **RQ1:** Does ResNet-18 transfer learning improve held-out results over
  small task-specific CNNs?
- **RQ2:** What do macro, balanced, and ranking metrics reveal beyond
  accuracy?
- **RQ3:** How much exact duplication and cross-split leakage exists in the
  downloaded datasets?
- **RQ4:** Can one application reliably preserve task-specific transforms,
  thresholds, and label semantics?
- **RQ5:** Do Grad-CAM maps provide plausible qualitative evidence of the
  regions used by the selected classifiers?

## 6. Scope and Contributions

Implemented scope includes still-image multi-face detection, landmark
alignment, five predictions, class probabilities, uncertainty flags,
annotated output, Grad-CAM artifacts, Streamlit interaction, and CLI JSON.
The work does not perform identification, video tracking, race inference, or
high-stakes decision support.

The principal contributions are:

- four independently validated dataset pipelines;
- persisted EDA, exclusions, hashes, split assignments, and metrics;
- controlled baseline and transfer-learning comparisons;
- an emotion augmentation ablation;
- validation-calibrated eyeglasses thresholding;
- selected-model Grad-CAM examples; and
- a cached, configuration-driven inference layer with two interfaces.

## 7. Theoretical Background and Related Work

### 7.1 Convolutional and residual learning

A two-dimensional convolution computes feature channel \(k\) at location
\((i,j)\) as

\[
z_{i,j,k}=b_k+\sum_{c}\sum_{u,v}W_{u,v,c,k}x_{i+u,j+v,c}.
\]

ReLU applies \(\max(0,z)\), pooling reduces spatial resolution, and batch
normalization standardizes mini-batch activations before a learned affine
transformation. Dropout randomly removes activations during training to
discourage co-adaptation.

Residual networks learn

\[
y=F(x;W)+S(x),
\]

where \(S\) is an identity or projection shortcut. This supports deeper
optimization by providing a direct gradient path [4]. ResNet-18 is compact
enough for this project while still offering ImageNet-pretrained visual
features through Torchvision [7].

### 7.2 Transfer learning

ImageNet pretraining supplies generic edge, texture, part, and shape features.
Replacing the final fully connected layer adapts the representation to a new
label space. Freezing the backbone first prevents large early updates; later
unfreezing `layer4` permits domain adaptation with a learning rate ten times
smaller.

### 7.3 Facial datasets and explainability

FER2013 emerged from the ICML representation-learning challenge [1]. UTKFace
is an in-the-wild age dataset distributed with age, gender, and race fields in
filenames [2]. CelebA contains more than 200,000 aligned celebrity images and
40 binary attributes [3]. MTCNN uses a cascade for detection and landmark
localization [5]. Grad-CAM weights late convolutional activations by output
gradients to produce a coarse class-discriminative heatmap [6].

## 8. System Requirements

**Table 2. Functional and quality requirements.**

| Category | Requirement | Implementation evidence |
|---|---|---|
| Input | JPEG/PNG upload or CLI path | Streamlit uploader and `infer_image.py` |
| Detection | Multiple faces, boxes, confidence, landmarks | MTCNN integration |
| Prediction | Five outputs per accepted face | `DeepFaceInferenceService` |
| Reproducibility | Seeded splits and experiments | YAML configurations, seed 42 |
| Integrity | Corruption and duplicate checks | Dataset preparation modules/reports |
| Evaluation | Task-appropriate held-out metrics | JSON reports and figures |
| Explainability | Grad-CAM for classifiers | Saved heatmaps |
| Portability | CPU/CUDA selection, Windows-safe loading | inference/training modules |
| Clarity | Academic modular repository | `src`, `scripts`, `configs`, `reports` |

The verified environment is PyTorch-based and includes Torchvision, Pillow,
NumPy, pandas, scikit-learn, Matplotlib, Seaborn, PyYAML, facenet-pytorch,
Streamlit, and pytest. Exact versions are governed by `requirements.txt` and
the active environment.

## 9. Repository and Software Architecture

```text
deepface_analytics/
├── app/                         # Streamlit entry point
├── configs/                     # Dataset, experiment, inference YAML
├── data/{raw,processed}/        # Local datasets and persisted splits
├── models/checkpoints/          # Selected and last model states
├── reports/{figures,metrics}/   # Evidence and documentation
├── scripts/                     # Preparation, training, comparison, inference
├── src/deepface_analytics/
│   ├── data/                    # Dataset implementations and transforms
│   ├── models/                  # Baseline, residual, ResNet-18 models
│   ├── training/                # Loops, losses, checkpointing
│   ├── evaluation/              # Metrics and plots
│   ├── explainability/          # Grad-CAM
│   └── inference_service.py     # Integrated prediction API
└── tests/                       # Unit and smoke tests
```

```mermaid
flowchart LR
    I[Uploaded image / CLI path] --> D[MTCNN detection]
    D --> A[Landmark alignment]
    A --> C[Accepted face crops]
    C --> E[Emotion ResNet-18]
    C --> AG[Age ResNet-18]
    C --> G[Gender-label ResNet-18]
    C --> M[Mask ResNet-18]
    C --> GL[Glasses ResNet-18]
    E --> R[Structured result]
    AG --> R
    G --> R
    M --> R
    GL --> R
    R --> UI[Streamlit cards / annotated image]
    R --> CLI[CLI JSON]
```

**Figure 1. Logical system architecture.** Detection and alignment are shared;
task models remain independent and converge only in a structured result.

**Table 3. System components.**

| Component | Input | Output | Main responsibility |
|---|---|---|---|
| Dataset preparation | Archive and annotations | Validated records/splits | Integrity, hashing, cleaning |
| Data loaders | Prepared records | Mini-batches | Deterministic transforms and train-only augmentation |
| Training | Batches and YAML | Best/last checkpoints, histories | Optimization and early stopping |
| Evaluation | Selected checkpoint, test split | JSON/CSV/figures | One-time held-out assessment |
| Grad-CAM | Model, image, target | Overlay | Qualitative localization |
| Inference service | RGB image | Face result objects | Detection, transforms, predictions |
| Streamlit/CLI | User input | Human/structured presentation | Demonstration interfaces |

## 10. Datasets

### 10.1 FER2013

The discovered archive contained the official CSV format with `emotion`,
`pixels`, and `Usage`. Pixel strings encode 2,304 grayscale values for a
48×48 image. Official `Training`, `PublicTest`, and `PrivateTest` assignments
were preserved as train, validation, and test after deterministic duplicate
exclusion.

**Table 4. FER2013 retained class counts.**

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Angry | 3,995 | 438 | 452 | 4,885 |
| Disgust | 436 | 41 | 38 | 515 |
| Fear | 4,097 | 449 | 480 | 5,026 |
| Happy | 7,215 | 866 | 846 | 8,927 |
| Sad | 4,830 | 626 | 575 | 6,031 |
| Surprise | 3,171 | 301 | 288 | 3,760 |
| Neutral | 4,965 | 588 | 596 | 6,149 |
| **Total** | **28,709** | **3,309** | **3,275** | **35,293** |

![FER2013 class distribution](figures/fer2013/class_distribution.png)

**Figure 2. FER2013 class distribution.** Disgust is severely
underrepresented, motivating weighted loss and macro-F1.

### 10.2 UTKFace

Labels were parsed from `age_gender_race_timestamp.jpg`. Age and binary
gender source label were retained; race was deliberately ignored. Ages range
from 1 to 116 (mean 33.25; median 29). Label 0 is recorded as male and label 1
as female, following the source dataset rather than asserting identity.

**Table 5. UTKFace validated population.**

| Quantity | Value |
|---|---:|
| Canonical image candidates | 23,708 |
| Valid unique retained | 23,314 |
| Invalid filenames/images | 4 |
| Excluded duplicate occurrences | 390 |
| Train / validation / test | 16,319 / 3,497 / 3,498 |
| Male-label / female-label retained | 12,184 / 11,130 |

![UTKFace age distribution](figures/utkface/age_distribution.png)

**Figure 3. UTKFace age distribution.** Uneven coverage and sparse older ages
make exact-age regression heteroscedastic and difficult.

### 10.3 Face-mask dataset

The archive was inspected rather than assigned assumed names. Its semantic
content resolved to `with_mask` and `without_mask`; it had no official split.
After deduplication, a seeded stratified 70/15/15 split was created.

**Table 6. Face-mask split counts.**

| Split | Without mask | With mask | Total |
|---|---:|---:|---:|
| Train | 2,602 | 2,470 | 5,072 |
| Validation | 558 | 529 | 1,087 |
| Test | 558 | 529 | 1,087 |
| **Total** | **3,718** | **3,528** | **7,246** |

![Mask representative samples](figures/mask/representative_samples.png)

**Figure 4. Face-mask samples.** The dataset varies in pose, background, mask
style, and coverage.

### 10.4 CelebA eyeglasses

All 202,599 aligned images matched both attribute and official partition rows.
The `Eyeglasses` value was mapped from -1/1 to no-glasses/glasses. After
duplicate exclusion, 202,468 unique records remained: 189,277 negative and
13,191 positive.

**Table 7. CelebA retained official partitions.**

| Split | No glasses | Glasses | Total |
|---|---:|---:|---:|
| Train | 152,167 | 10,520 | 162,687 |
| Validation | 18,456 | 1,383 | 19,839 |
| Test | 18,654 | 1,288 | 19,942 |

CPU experiments used a seed-42 balanced training subset of 5,000 examples per
class. Full validation and test prevalence was retained. Results are therefore
identified as **subset-training experiments**, not full-CelebA training.

![CelebA class percentages](figures/glasses/class_percentages.png)

**Figure 5. CelebA eyeglasses prevalence.** The 14.465:1 training imbalance
explains why accuracy alone is inadequate.

## 11. Data Integrity, Cleaning, and Leakage Control

ZIP archives were checked for readability, CRC failure, and unsafe traversal
paths before extraction. Pillow verification and actual decoding identified
corrupt image files. FER rows were checked for required columns, valid emotion
indices, numeric pixels, and exactly 2,304 values. UTKFace filenames were
validated before label extraction. CelebA image, attribute, and partition
identifiers were joined one-to-one.

SHA-256 exact hashing identified repeated content. Deduplication occurred
before creating new splits. Where official partitions existed, retained
records were not reassigned; deterministic priority excluded later duplicate
occurrences. The resulting prepared split files contain zero measured
cross-split exact-hash leakage.

**Table 8. Integrity and duplicate audit.**

| Dataset | Original/candidate | Invalid | Duplicate groups | Duplicate occurrences excluded | Retained | Cross-split leakage after cleaning |
|---|---:|---:|---:|---:|---:|---:|
| FER2013 | 35,887 | 0 | 1,516 | 594 | 35,293 | 0 |
| UTKFace | 23,708 canonical | 4 | 375 | 390 | 23,314 | 0 |
| Mask | 7,553 | 0 | 269 | 307 | 7,246 | 0 |
| CelebA | 202,599 | 0 | 130 | 131 | 202,468 | 0 |

![FER2013 duplicate analysis](figures/fer2013/duplicate_analysis.png)

**Figure 6. FER2013 duplicate analysis.** The audit found 557 duplicate groups
that originally crossed official partitions, demonstrating why leakage checks
were necessary.

## 12. Exploratory Data Analysis

EDA was run before modeling and persisted as figures and Markdown summaries.
FER2013 analysis covers class distribution, decoded examples, duplicates,
missing values, and pixel statistics. UTKFace covers age, gender-source-label
balance, examples, invalid records, and duplicates. Mask analysis covers class
and split counts, image dimensions, examples, exclusions, and duplicates.
CelebA analysis covers natural and subset prevalence, splits, representative
samples, duplicate structure, and difficult low-contrast examples.

![FER2013 sample images](figures/fer2013/sample_images.png)

**Figure 7. FER2013 examples.** Low spatial resolution and ambiguous facial
configurations place a natural ceiling on seven-class separation.

![FER2013 pixel distribution](figures/fer2013/pixel_distribution.png)

**Figure 8. FER2013 pixel statistics.** The plot validates decoded intensity
ranges and informs scaling.

![UTKFace gender distribution](figures/utkface/gender_distribution.png)

**Figure 9. UTKFace gender-source-label distribution.** The source labels are
less imbalanced than FER emotions or CelebA eyeglasses.

![Mask image-size distribution](figures/mask/image_size_distribution.png)

**Figure 10. Mask image dimensions.** Heterogeneous original dimensions
justify consistent resizing before batching.

![CelebA difficult examples](figures/glasses/difficult_low_contrast_examples.png)

**Figure 11. Low-contrast CelebA examples.** Small, occluded, or low-contrast
eye regions help explain the positive-class difficulty.

## 13. Preprocessing and Augmentation

FER baseline and residual models consume normalized 48×48 grayscale images.
Its ResNet-18 path resizes to 96×96 and repeats the channel three times before
ImageNet normalization. Selected UTKFace and mask ResNet-18 models use 96×96
RGB; the glasses ResNet-18 uses 64×64 RGB. Transfer models use ImageNet mean
\((0.485,0.456,0.406)\) and standard deviation
\((0.229,0.224,0.225)\).

Training transforms apply mild label-preserving operations such as horizontal
flip, small rotation, translation, scaling, and restrained photometric
variation where configured. Validation and test transforms are deterministic.
No augmentation is applied after split selection, and no random transform is
used for model selection or final evaluation.

FER2013 has a controlled no-augmentation versus configured-augmentation
ablation. CelebA avoids aggressive random erasing because removing the eye
region could destroy the label-defining evidence. Inference reproduces each
selected model's size, channels, and normalization from
`configs/inference.yaml`.

## 14. Model Architectures

### 14.1 Conventional baseline CNNs

The FER baseline contains three blocks:
`Conv(1→32)-BN-ReLU-Pool`,
`Conv(32→64)-BN-ReLU-Pool`, and
`Conv(64→128)-BN-ReLU-Pool`. Its 6×6×128 representation feeds
`Linear(4608→256)-ReLU-Dropout(0.3)-Linear(256→7)`.

The RGB age/gender baseline uses the same 32/64/128 progression followed by
adaptive average pooling. A 128-unit hidden layer, ReLU, dropout 0.3, and final
task head produce two gender logits or one age scalar. Mask and glasses
baselines use the RGB convolutional extractor, adaptive pooling, dropout, and
two logits.

Age outputs are bounded:

\[
\hat a=116\,\sigma(z),
\]

which prevents impossible negative predictions and respects the prepared age
range.

### 14.2 Custom residual emotion CNN

The residual model starts with a 1→32 convolution and then uses residual
blocks at widths 64, 128, and 256. The first block at each new width downsamples
with stride 2 and uses a projection shortcut when dimensions differ. Adaptive
average pooling produces 256 features, followed by dropout 0.3 and seven
logits. It is emotion-only: no age, gender, mask, or glasses heads are present.

### 14.3 ResNet-18 transfer models

Torchvision's official ImageNet-pretrained ResNet-18 has a 7×7 stem, max
pooling, and four residual stages with two basic blocks each. The 512-feature
global representation feeds a replaced head:

- emotion: dropout and `Linear(512,7)`;
- age: dropout and `Linear(512,1)`, then bounded sigmoid scaling;
- gender, mask, glasses: dropout and `Linear(512,2)`.

The frozen phase trains only the new head. Fine-tuning freezes earlier
features, unfreezes `layer4`, and keeps the head trainable. Grad-CAM targets
`layer4[-1].conv2`.

## 15. Training Methodology

All experiments use seed 42 and AdamW with weight decay \(10^{-4}\). AdamW
decouples weight decay from adaptive gradient updates [9]. A cosine annealing
scheduler changes learning rate over stage epoch \(t\):

\[
\eta_t=\eta_{\min}+\frac{1}{2}(\eta_{\max}-\eta_{\min})
\left(1+\cos\frac{\pi t}{T_{\max}}\right).
\]

Classifiers minimize weighted cross-entropy,

\[
\mathcal{L}_{CE}=-\frac{1}{N}\sum_{i=1}^N
w_{y_i}\log\frac{\exp(z_{i,y_i})}{\sum_c\exp(z_{i,c})}.
\]

FER weights are inversely derived from training-class counts. UTKFace gender
uses training class weights. Mask weighting is enabled only if the measured
imbalance ratio exceeds 1.5; its 1.054 ratio did not justify weights.
Eyeglasses combines a balanced training subset with weights constructed from
that training configuration.

Age minimizes Smooth L1 with \(\beta=5\):

\[
\mathcal L(a,\hat a)=
\begin{cases}
\frac{(a-\hat a)^2}{2\beta},&|a-\hat a|<\beta\\
|a-\hat a|-\frac{\beta}{2},&\text{otherwise}.
\end{cases}
\]

Best checkpoints are selected by validation macro-F1 for emotion, validation
F1 for binary classifiers, and minimum validation MAE for age. Patience-based
early stopping applies within configured stages. Best and last checkpoints,
epoch histories, optimizer state, and scheduler state support audit and
resume. Test data does not influence checkpoint or threshold selection.

**Table 9. Exact experiment configurations.**

| Experiment | Image / batch | Epoch plan | LR plan | Dropout / patience | Selection |
|---|---|---|---|---|---|
| Emotion baseline, no aug | 48 gray / 128 | 4 | 0.001 cosine | 0.3 / 2 | val macro-F1 |
| Emotion baseline, aug | 48 gray / 128 | 4 | 0.001 cosine | 0.3 / 2 | val macro-F1 |
| Emotion residual | 48 gray / 128 | 2 | 0.001 cosine | 0.3 / 2 | val macro-F1 |
| Emotion ResNet-18 | 96 RGB / 64 | 1 frozen + 1 layer4 | 0.001 → 0.0001 | 0.3 / 2 | val macro-F1 |
| Gender baseline | 64 RGB / 128 | 2 | 0.001 cosine | 0.3 / 2 | val F1 |
| Gender ResNet-18 | 96 RGB / 64 | 1 frozen + 1 layer4 | 0.001 → 0.0001 | 0.3 / 2 | val F1 |
| Age baseline | 64 RGB / 128 | 2 | 0.001 cosine | 0.3 / 2 | min val MAE |
| Age ResNet-18 | 96 RGB / 64 | 1 frozen + 1 layer4 | 0.001 → 0.0001 | 0.3 / 2 | min val MAE |
| Mask baseline | 64 RGB / 128 | up to 8 | 0.001 cosine | 0.3 / 3 | val F1 |
| Mask ResNet-18 | 96 RGB / 64 | 3 frozen + 4 layer4 | 0.001 → 0.0001 | 0.3 / 3 | val F1 |
| Glasses baseline subset | 48 RGB / 128 | up to 5 | 0.001 cosine | 0.3 / 2 | val F1 at 0.5 |
| Glasses ResNet subset | 64 RGB / 128 | 2 frozen + 2 layer4 | 0.001 → 0.0001 | 0.3 / 2 | val F1 at 0.5 |

## 16. Evaluation Methodology

For \(K\) classes, accuracy is
\(\sum_i \mathbf{1}(\hat y_i=y_i)/N\). Per-class precision, recall, and F1 are

\[
P_c=\frac{TP_c}{TP_c+FP_c},\quad
R_c=\frac{TP_c}{TP_c+FN_c},\quad
F1_c=\frac{2P_cR_c}{P_c+R_c}.
\]

Macro-F1 averages \(F1_c\) equally; weighted F1 weights by support. Balanced
accuracy averages class recalls. ROC-AUC summarizes true-positive versus
false-positive ranking; PR-AUC is emphasized for rare eyeglasses because
precision responds directly to false-positive burden.

Age uses

\[
MAE=\frac1N\sum_i|a_i-\hat a_i|,\quad
RMSE=\sqrt{\frac1N\sum_i(a_i-\hat a_i)^2},
\]
\[
R^2=1-\frac{\sum_i(a_i-\hat a_i)^2}
{\sum_i(a_i-\bar a)^2}.
\]

Confusion matrices, normalized matrices, classification reports, curves,
per-class charts, and correct/incorrect examples complement scalar metrics.
Model selection precedes one evaluation on the untouched test split.

## 17. Emotion Recognition Experiments

**Table 10. FER2013 experiment results.**

| Model | Best val epoch | Val macro-F1 | Test accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | Duration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline, no augmentation | 4 | 0.4043 | 0.4730 | 0.4805 | 0.4019 | 0.4627 | 779.84 s |
| Baseline, augmentation | 4 | 0.3483 | 0.4116 | 0.4016 | 0.3448 | 0.4032 | 903.42 s |
| Custom residual | 2 | 0.2210 | 0.2626 | 0.3069 | 0.2324 | 0.2697 | 2,200.35 s |
| ResNet-18 | 2 | **0.4081** | **0.4800** | 0.4374 | **0.4050** | **0.4648** | 1,755.44 s |

The augmentation ablation did not improve this short four-epoch baseline run;
the no-augmentation control was stronger. This does not prove augmentation is
generally harmful—it shows that the configured transform and limited schedule
did not pay off. The randomly initialized residual network was also
undertrained relative to its capacity. ResNet-18 achieved the strongest
validation macro-F1 and was selected, though the baseline's higher balanced
test accuracy illustrates metric-dependent behavior.

![Emotion training loss](figures/emotion/resnet18_transfer_loss.png)

**Figure 12. Emotion ResNet-18 loss history.** The two-stage schedule is short
and CPU-constrained; it should not be interpreted as converged large-scale
training.

![Emotion normalized confusion matrix](figures/emotion/resnet18_transfer_confusion_matrix_normalized.png)

**Figure 13. Emotion normalized confusion matrix.** Per-class recall varies
substantially, supporting macro reporting rather than accuracy alone.

## 18. Age and Gender Experiments

**Table 11. UTKFace model comparison.**

| Task/model | Best validation | Test metrics | Duration |
|---|---:|---|---:|
| Gender baseline | F1 0.7749 | Acc 0.7430; P 0.6711; R 0.9047; F1 0.7706; AUC 0.8661 | 738.67 s |
| Gender ResNet-18 | F1 **0.8693** | Acc **0.8691**; P 0.8560; R 0.8724; F1 **0.8641**; AUC **0.9471** | 1,108.12 s |
| Age baseline | MAE 11.8064 | MAE 11.720; RMSE 15.720; R² 0.3737 | 755.98 s |
| Age ResNet-18 | MAE **7.8782** | MAE **7.981**; RMSE **11.077**; R² **0.6890** | 1,244.21 s |

Transfer learning clearly improved both UTKFace tasks. The age MAE means an
average absolute error near eight years, not reliable chronological
measurement for an individual. The gender output is the probability of the
dataset's binary source label; it is not an inference of gender identity.

![Gender confusion matrix](figures/age_gender/gender_resnet18_confusion_matrix.png)

**Figure 14. Gender-label normalized confusion matrix.** The selected model
shows relatively balanced class recall on this split.

![Age predictions](figures/age_gender/age_resnet18_predictions.png)

**Figure 15. Age predictions against targets.** Dispersion around the ideal
diagonal visualizes regression error and likely regression toward common ages.

## 19. Face-Mask Experiments

**Table 12. Mask model comparison.**

| Model | Best epoch / val F1 | Accuracy | Precision | Recall | F1 | Balanced acc. | ROC-AUC | Duration |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 7 / 0.9272 | 0.9098 | 0.9217 | 0.8904 | 0.9058 | 0.9093 | 0.9689 | 1,046.03 s |
| ResNet-18 | 7 / **0.9869** | **0.9788** | **0.9617** | **0.9962** | **0.9786** | **0.9793** | **0.9972** | 1,672.02 s |

The selected test confusion matrix is \([[537,21],[2,527]]\). Only two
with-mask test images were missed, while 21 without-mask images were falsely
classified as with-mask. ResNet-18 improved all principal metrics over the
baseline. No weighted loss was used because class imbalance did not exceed the
predeclared 1.5 ratio threshold.

![Mask normalized confusion matrix](figures/mask/mask_resnet18_normalized_confusion_matrix.png)

**Figure 16. Mask normalized confusion matrix.** High recall in both classes
supports the balanced-accuracy result.

![Mask ROC curve](figures/mask/mask_resnet18_roc_curve.png)

**Figure 17. Mask ROC curve.** Ranking performance is strong on the prepared
test population, but does not establish robustness to new domains.

## 20. Eyeglasses Experiments

CelebA's rare positive class required explicit threshold calibration. The
training subset was balanced, while validation/test retained natural
prevalence. Candidate thresholds \(0.05,0.055,\ldots,0.95\) were evaluated on
validation predictions only. The ResNet-18 threshold maximizing validation
positive F1 was 0.870 and was then fixed for test inference.

**Table 13. Eyeglasses subset experiment comparison at validation-selected thresholds.**

| Model | Best epoch | Default-threshold val F1 | Selected threshold | Test accuracy | Balanced acc. | Positive F1 | ROC-AUC | PR-AUC | Duration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 5 | **0.4547** | 0.730 | 0.9386 | 0.7399 | 0.5185 | 0.9074 | 0.5388 | 1,353.58 s |
| ResNet-18 | 4 | 0.3754 | 0.870 | **0.9417** | **0.7451** | **0.5350** | **0.9123** | **0.5705** | 38,167.36 s |

The baseline had the higher checkpoint-selection F1 at the default 0.5
threshold. ResNet-18 nevertheless had the stronger validation-calibrated test
operating point and ranking metrics. This is a nuanced result, not evidence
that every selection criterion unanimously preferred ResNet-18.

At threshold 0.870, precision is 0.5515, recall 0.5194, specificity 0.9708,
and the confusion matrix is \([[18110,544],[619,669]]\). At 0.5, accuracy
falls to 0.8227 while recall rises to 0.8377 and precision falls to 0.2449.
Thresholding therefore changes the operational trade-off, not ROC-AUC or
PR-AUC.

![Eyeglasses precision-recall curve](figures/glasses/glasses_resnet18_subset_precision_recall_curve.png)

**Figure 18. Eyeglasses precision-recall curve.** Performance must be judged
against low positive prevalence; PR-AUC is more informative than accuracy.

![Eyeglasses confidence distribution](figures/glasses/glasses_resnet18_subset_confidence_distribution.png)

**Figure 19. Eyeglasses confidence distribution.** The vertical operating
threshold separates predictions conservatively to limit false positives.

## 21. Consolidated Results and Discussion

**Table 14. Consolidated selected-model results.**

| Task | Dataset | Accuracy | Primary quality metrics | Interpretation |
|---|---|---:|---|---|
| Emotion | FER2013 | 0.4800 | Macro-F1 0.4050 | Most difficult categorical task; class imbalance and ambiguity |
| Gender source label | UTKFace | 0.8691 | F1 0.8641; ROC-AUC 0.9471 | Dataset-label prediction only |
| Age | UTKFace | — | MAE 7.981; RMSE 11.077; R² 0.6890 | Approximate regression, not exact measurement |
| Mask | Mask dataset | 0.9788 | F1 0.9786; ROC-AUC 0.9972 | Strong within-dataset discrimination |
| Eyeglasses | CelebA | 0.9417 | F1 0.5350; ROC-AUC 0.9123; PR-AUC 0.5705 | Accuracy inflated by negative prevalence; threshold 0.870 |

RQ1 is supported for age, gender, mask, and selected emotion validation
macro-F1, but the magnitude varies. RQ2 is strongly supported: glasses
accuracy is high while positive F1 is moderate; emotion balanced accuracy and
macro-F1 reveal different class behavior. RQ3 is supported by hundreds of
excluded duplicates and zero retained exact-hash leakage. RQ4 is implemented
through configuration-driven transforms and independent heads. RQ5 receives
qualitative, not causal, support from Grad-CAM.

Cross-task rankings would be invalid. Mask labels are visually salient and
the dataset is balanced; FER classes are ambiguous; age is continuous;
CelebA positives are rare. Differences reflect dataset difficulty, label
quality, prevalence, splits, and metrics as well as model quality.

## 22. Explainable AI with Grad-CAM

For target score \(y^c\) and activation map \(A^k\), Grad-CAM computes

\[
\alpha_k^c=\frac{1}{Z}\sum_i\sum_j
\frac{\partial y^c}{\partial A_{ij}^k},\qquad
L_{\mathrm{Grad-CAM}}^c=\mathrm{ReLU}\left(\sum_k\alpha_k^cA^k\right).
\]

The map is normalized, resized, colorized, and overlaid on the input. The
selected ResNet-18 models expose the last convolution in `layer4`, allowing
consistent implementation. Emotion examples cover at least four classes;
gender, mask, and glasses artifacts cover representative decisions.

![Emotion Grad-CAM](figures/emotion/resnet18_transfer_gradcam.png)

**Figure 20. Emotion Grad-CAM.** Activations indicate spatial evidence used by
several predicted classes; they do not prove recognition of psychological
state.

![Gender Grad-CAM](figures/age_gender/gender_resnet18_gradcam.png)

**Figure 21. Gender-label Grad-CAM.** The overlay is a debugging aid and may
also expose reliance on contextual or biased visual cues.

![Mask Grad-CAM without mask](figures/mask/mask_resnet18_gradcam_without_mask.png)

**Figure 22. Mask Grad-CAM.** Attention around the lower face is plausible,
but plausibility is not a robustness guarantee.

![Eyeglasses Grad-CAM](figures/glasses/glasses_resnet18_subset_gradcam_glasses.png)

**Figure 23. Eyeglasses Grad-CAM.** Emphasis near the eye region is consistent
with the label; frames, reflections, and occlusion can still confound it.

Grad-CAM is low-resolution, gradient-dependent, and sensitive to model state.
It cannot demonstrate causality, fairness, calibration, or correctness. It
should be paired with error analysis and counterfactual testing in future work.

## 23. Integrated Inference Architecture

The final service loads five selected checkpoints strictly and places models
in `eval()` mode. `torch.inference_mode()` disables gradient tracking.
Device selection supports CUDA when available and CPU otherwise.

MTCNN detects multiple faces with a minimum confidence of 0.90. Detections
smaller than 40×40 are rejected. Five landmarks support affine alignment of
the eyes and nose. Each accepted aligned crop branches into:

**Table 15. Inference-time task configuration.**

| Task | Input | Normalization | Decision |
|---|---|---|---|
| Emotion | grayscale repeated to RGB, 96×96 | ImageNet | 7-way argmax |
| Age | RGB, 96×96 | ImageNet | bounded scalar |
| Gender label | RGB, 96×96 | ImageNet | 2-way softmax |
| Mask | RGB, 96×96 | ImageNet | 2-way softmax |
| Glasses | RGB, 64×64 | ImageNet | positive probability ≥ 0.870 |

Classification outputs include label, confidence, probabilities, and an
`uncertain` flag below 0.60 confidence. Each face result includes face number,
bounding box, detection confidence, expression, estimated age, gender source
label, mask, and glasses. Age is constrained to 0–116 at inference.

## 24. Streamlit and Command-Line Applications

Streamlit uses resource caching so detector and checkpoint loading occurs once
per process. A user uploads an image, starts analysis, sees accepted face
boxes, and receives a per-face card with all predictions. Confidence and
uncertainty are presented as model outputs, not guarantees. Ethical and
limitation language is part of the application rather than hidden in a report.

The CLI accepts an image path, emits structured JSON, and can save an annotated
image. This makes integration testable without a browser.

![Final CLI annotated output](inference/cli_smoke_annotated.png)

**Figure 24. Verified CLI smoke output.** The annotated image demonstrates the
end-to-end detector, alignment, five-model inference, and rendering path.

> **Figure 25 placeholder — Streamlit overview screenshot.** Capture the
> application after uploading a licensed multi-face image and save as
> `reports/figures/final/streamlit_overview.png`.

> **Figure 26 placeholder — Streamlit per-face results.** Capture prediction
> cards, confidences, and uncertainty messaging and save as
> `reports/figures/final/streamlit_face_results.png`.

## 25. Testing, Reproducibility, Ethics, and Limitations

### 25.1 Testing and reproducibility

Tests cover archive parsing, class mapping, deterministic splitting,
duplicate-leakage prevention, output shapes, output-class counts, loss
construction, threshold selection, inference serialization, and short
training smoke paths. Static validation includes compileall, package and
script imports, Streamlit import, and `pip check`.

Experiment reproduction uses immutable YAML configurations and persisted
processed splits. Seeds, transforms, checkpoint criteria, histories, and
evaluation artifacts are stored. Determinism can still vary across PyTorch,
hardware, and low-level kernels [10].

### 25.2 Ethical considerations

Faces are personal data. Dataset terms, consent context, retention, and
licensing must be reviewed before redistribution or deployment. This
repository should not commit raw datasets. Outputs must not be used for
medical, employment, education, policing, immigration, access-control,
insurance, or surveillance decisions.

FER emotion labels describe annotated appearance and cannot establish inner
emotion. UTKFace's binary field is a source annotation and excludes many
identities. Age estimates may be biased by demographic and photographic
coverage. Mask and eyeglasses predictions can fail under occlusion, unusual
styles, pose, lighting, and domain shift. Grad-CAM does not certify fairness.

### 25.3 Limitations and threats to validity

- Training budgets were deliberately short and CPU-constrained.
- CelebA training used a 10,000-image balanced subset.
- No external-domain or demographic subgroup evaluation was completed.
- Exact hashing does not detect all near duplicates.
- MTCNN failure prevents all downstream predictions.
- Face alignment and resizing may remove task-relevant detail.
- Probabilities were not formally calibrated.
- Glasses threshold 0.870 reflects the validation prevalence and chosen F1
  objective; other applications require different costs.
- Test sets represent their source datasets, not all real-world faces.
- Streamlit screenshots remain a manual submission task.

## 26. Conclusion and Future Work

DeepFace Analytics demonstrates a complete, evidence-driven academic
deep-learning workflow. It validates heterogeneous datasets, removes measured
duplicate leakage, establishes baselines, applies transfer learning, selects
models without test tuning, reports imbalance-aware metrics, provides
Grad-CAM explanations, and integrates five models into a multi-face
application.

The strongest practical results came from ResNet-18 for UTKFace age/gender and
mask classification. Emotion remains challenging. Eyeglasses demonstrates why
rare-class evaluation and threshold calibration matter: 0.9417 accuracy
coexists with only 0.5350 positive F1.

Future work should include longer budget-matched training, automated
hyperparameter search using validation only, near-duplicate detection,
probability calibration, cross-dataset testing, subgroup performance audits,
cost-sensitive thresholding, stronger face-alignment ablations, multi-task
shared-backbone experiments on genuinely co-labelled data, ONNX optimization,
and carefully consented user studies of interface comprehension.

## References

[1] I. J. Goodfellow et al., “Challenges in Representation Learning: A Report
on Three Machine Learning Contests,” *Neural Networks*, vol. 64, pp. 59–63,
2015. https://arxiv.org/abs/1307.0414

[2] Z. Zhang, Y. Song, and H. Qi, “Age Progression/Regression by Conditional
Adversarial Autoencoder,” *Proceedings of CVPR*, 2017.
https://openaccess.thecvf.com/content_cvpr_2017/html/Zhang_Age_ProgressionRegression_by_CVPR_2017_paper.html

[3] Z. Liu, P. Luo, X. Wang, and X. Tang, “Deep Learning Face Attributes in
the Wild,” *Proceedings of ICCV*, 2015.
https://doi.org/10.1109/ICCV.2015.425

[4] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image
Recognition,” *Proceedings of CVPR*, 2016.
https://doi.org/10.1109/CVPR.2016.90

[5] K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, “Joint Face Detection and
Alignment Using Multitask Cascaded Convolutional Networks,” *IEEE Signal
Processing Letters*, 2016. https://arxiv.org/abs/1604.02878

[6] R. R. Selvaraju et al., “Grad-CAM: Visual Explanations From Deep Networks
via Gradient-Based Localization,” *Proceedings of ICCV*, 2017.
https://doi.org/10.1109/ICCV.2017.74

[7] PyTorch Contributors, “Torchvision ResNet-18 and pretrained weights
documentation.” https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

[8] Streamlit, “Streamlit documentation.” https://docs.streamlit.io/

[9] I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,”
*ICLR*, 2019. https://arxiv.org/abs/1711.05101

[10] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep
Learning Library,” *NeurIPS*, 2019.
https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html

[11] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *JMLR*,
vol. 12, pp. 2825–2830, 2011.
https://jmlr.org/papers/v12/pedregosa11a.html

[12] Face Mask Dataset, downloaded archive used in this repository.
**[Dataset author, canonical URL, license, and access date to verify before
submission.]**

[13] T. Esler, “facenet-pytorch,” software repository.
https://github.com/timesler/facenet-pytorch

## Appendices

### Appendix A — Reproduction commands

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts/prepare_fer2013.py
python scripts/run_emotion_experiment.py --config configs/emotion/baseline_no_augmentation.yaml
python scripts/run_emotion_experiment.py --config configs/emotion/baseline_augmentation.yaml
python scripts/run_emotion_experiment.py --config configs/emotion/residual.yaml
python scripts/run_emotion_experiment.py --config configs/emotion/resnet18.yaml
python scripts/compare_emotion_models.py

python scripts/prepare_utkface.py
python scripts/run_age_gender_experiment.py --config configs/age_gender/gender_baseline.yaml
python scripts/run_age_gender_experiment.py --config configs/age_gender/gender_resnet18.yaml
python scripts/run_age_gender_experiment.py --config configs/age_gender/age_baseline.yaml
python scripts/run_age_gender_experiment.py --config configs/age_gender/age_resnet18.yaml
python scripts/compare_age_gender_models.py

python scripts/prepare_mask_dataset.py
python scripts/run_mask_experiment.py --config configs/mask/baseline.yaml
python scripts/run_mask_experiment.py --config configs/mask/resnet18.yaml
python scripts/compare_mask_models.py

python scripts/prepare_celeba_glasses.py
python scripts/run_glasses_experiment.py --config configs/glasses/baseline.yaml
python scripts/run_glasses_experiment.py --config configs/glasses/resnet18.yaml
python scripts/compare_glasses_models.py

streamlit run app/main.py
python scripts/infer_image.py --image path\to\image.jpg --output reports\inference\annotated.png
```

The training commands document reproducibility; do not rerun them merely to
export this report. Dataset archives and checkpoints must be locally present.

### Appendix B — Final validation commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts app tests
.\.venv\Scripts\python.exe -c "import deepface_analytics"
.\.venv\Scripts\python.exe -c "import streamlit; import app.main"
.\.venv\Scripts\python.exe -m pip check
```

### Appendix C — Artifact map

| Evidence | Location |
|---|---|
| Dataset summaries | `reports/*_dataset_summary.md` |
| Experiment histories and metrics | `reports/metrics/{emotion,age_gender,mask,glasses}/` |
| EDA and evaluation figures | `reports/figures/` |
| Experiment configurations | `configs/` |
| Checkpoints | `models/checkpoints/` |
| Final inference summary | `reports/final_model_summary.md` |
| Streamlit application | `app/main.py` |
| CLI | `scripts/infer_image.py` |
| Tests | `tests/` |

### Appendix D — Selected checkpoint inventory

The final application expects the validation-selected ResNet-18 checkpoint for
each of emotion, age, gender, mask, and eyeglasses under the task directories
in `models/checkpoints/`. Checkpoints are large generated artifacts and may be
excluded from Git; submission must either package them separately or provide
an institution-approved retrieval mechanism. Their contents must not be
modified during documentation export.

### Appendix E — Data dictionary for integrated output

| Field | Type | Meaning |
|---|---|---|
| `face_number` | integer | One-based face identifier |
| `bounding_box` | four numbers | Detected image coordinates |
| `detection_confidence` | float | MTCNN detection score |
| `emotion` | object | Label, confidence, uncertainty, probabilities |
| `estimated_age` | float | Bounded apparent-age estimate |
| `gender_class` | object | UTKFace source-label prediction |
| `mask` | object | With/without mask prediction |
| `glasses` | object | Thresholded eyeglasses prediction |

### Appendix F — Manual submission placeholders

- Replace title-page identity placeholders.
- Verify and complete the face-mask dataset citation and licence.
- Record dataset download/access dates if required by the university.
- Capture Figures 25 and 26 using a licensed demonstration image.
- Add university declaration, word-count statement, and AI-assistance
  disclosure if required.
- Confirm that public repository contents comply with every dataset licence.

### Appendix G — Metric provenance

Headline results derive from:

- `reports/metrics/emotion/resnet18_transfer_test_metrics.json`;
- `reports/metrics/age_gender/gender_resnet18_test_metrics.json`;
- `reports/metrics/age_gender/age_resnet18_test_metrics.json`;
- `reports/metrics/mask/mask_resnet18_test_metrics.json`; and
- `reports/metrics/glasses/glasses_resnet18_subset_test_metrics.json`.

Comparison tables derive from the associated task comparison CSV/Markdown
artifacts. Rounded values in prose are presentation values; JSON files remain
the machine-readable source of truth.

### Appendix H — Hyperparameter provenance

Table 9 is derived from the committed YAML files under
`configs/emotion/`, `configs/age_gender/`, `configs/mask/`, and
`configs/glasses/`. Training code confirms weighted cross-entropy, Smooth L1
with beta 5, AdamW, cosine scheduling, stage freezing, early stopping, and
validation-only threshold selection.

### Appendix I — Known non-committable or review-required files

Do not commit `.venv/`, Python caches, pytest caches, coverage output, raw or
extracted datasets, or credentials. Checkpoint inclusion depends on repository
size and hosting rules. Generated reports and small figures are appropriate
submission evidence unless licensing or size rules state otherwise.

### Appendix J — Glossary

| Term | Meaning |
|---|---|
| Backbone | Feature-extraction portion of a network |
| Checkpoint | Saved model and training state |
| Data leakage | Information from evaluation data influencing training/selection |
| Fine-tuning | Updating pretrained parameters on the target task |
| Grad-CAM | Gradient-weighted class activation mapping |
| Macro-F1 | Equal-weight mean of per-class F1 |
| PR-AUC | Area under precision-recall curve |
| ROC-AUC | Area under receiver operating characteristic curve |
| Source label | Annotation supplied by a dataset, not verified identity |
| Transfer learning | Adapting features learned on another dataset |
