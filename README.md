# DeepFace Analytics

DeepFace Analytics is a complete PyTorch university project that detects one or
more faces and independently predicts:

- appearance-based facial expression;
- estimated exact age;
- the binary gender class defined by UTKFace;
- face-mask status;
- eyeglasses status.

The repository covers the full deep-learning lifecycle: archive validation,
EDA, cleaning, duplicate-leakage prevention, augmentation, baseline CNNs,
custom residual learning, ResNet-18 transfer learning, validation-based model
selection, held-out evaluation, Grad-CAM, multi-face inference, Streamlit, and
CLI output.

> Age is an estimate. Expression is not a reliable reading of internal mental
> state. The UTKFace gender output reproduces binary dataset labels and is not
> verified gender identity. This project performs no identity recognition.

## Architecture

```mermaid
flowchart LR
    A[Upload, camera, or CLI image] --> B[MTCNN detection and alignment]
    B --> C[Aligned face crops]
    C --> E[Emotion transform<br/>gray→RGB 96×96]
    C --> A1[Age transform<br/>RGB 96×96]
    C --> G[Gender-label transform<br/>RGB 96×96]
    C --> M[Mask transform<br/>RGB 96×96]
    C --> L[Glasses transform<br/>RGB 64×64]
    E --> R1[Emotion ResNet-18]
    A1 --> R2[Age ResNet-18]
    G --> R3[Gender-label ResNet-18]
    M --> R4[Mask ResNet-18]
    L --> R5[Glasses ResNet-18<br/>threshold 0.870]
    R1 --> O[Structured per-face results]
    R2 --> O
    R3 --> O
    R4 --> O
    R5 --> O
    O --> UI[Annotated image, Streamlit cards, JSON]
```

The five task probabilities remain independent. Models are cached once,
executed in evaluation mode under `torch.inference_mode()`, and supplied with
the exact preprocessing used during training.

## Datasets

| Dataset | Task | Retained data and policy |
|---|---|---|
| FER2013 | Seven-class expression | 35,293 samples; official splits; exact cross-split duplicates removed |
| UTKFace | Age and binary source label | 23,314 unique images; filename labels; stratified splits |
| Face Mask Dataset | Mask / no mask | 7,246 unique images; seed-42 stratified 70/15/15 split |
| CelebA | Eyeglasses | 202,468 unique retained images; official assignments; 10,000-image balanced training subset |

Raw, extracted, and processed datasets are ignored by Git. Obtain them under
their respective licenses and place their ZIP files in `data/raw/`.

## Verified selected-model results

| Task | Selected model | Held-out result |
|---|---|---|
| Emotion | ResNet-18 | Accuracy **0.4800**; macro-F1 **0.4050** |
| Age | ResNet-18 | MAE **7.981 years**; RMSE **11.077**; R² **0.6890** |
| Dataset gender label | ResNet-18 | Accuracy **0.8691**; F1 **0.8641**; ROC-AUC **0.9471** |
| Mask | ResNet-18 | Accuracy **0.9788**; F1 **0.9786**; ROC-AUC **0.9972** |
| Eyeglasses at 0.870 | ResNet-18 subset experiment | Accuracy **0.9417**; positive F1 **0.5350**; ROC-AUC **0.9123**; PR-AUC **0.5705** |

Metrics come from different datasets and held-out test partitions. They are
**not directly comparable**.

## Installation

Python 3.11 or 3.12 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Selected checkpoints must be available at the paths listed in
`configs/inference.yaml`. They are ignored by Git by default because of their
size.

Validate the environment:

```powershell
python -m pytest -q
python -m compileall -q src scripts app tests
python -m pip check
```

## Streamlit application

```powershell
.\.venv\Scripts\streamlit.exe run app\main.py
```

Features include image upload, still-frame camera capture, multi-face analysis,
downloadable annotation, one result card per face, raw probability display,
model metrics, and limitations/ethics guidance.

## CLI inference

```powershell
.\.venv\Scripts\python.exe scripts\infer_image.py path\to\image.jpg `
  --output-image reports\inference\annotated.png `
  --output-json reports\inference\predictions.json
```

The JSON contains face boxes, detector confidence, estimated age, labels,
classification confidence, uncertainty flags, and raw probability
dictionaries.

## Explainability

Grad-CAM examples are stored under `reports/figures/` for selected supported
models. They provide qualitative localization evidence—for example, the lower
face for masks and eye region for glasses—but do not prove causality,
correctness, or fairness.

## Repository structure

```text
app/                         Streamlit application
configs/                     Dataset, experiment, and inference configuration
docs/                        Architecture, presentation, demo, submission guide
reports/
  figures/                   EDA, curves, matrices, Grad-CAM
  metrics/                   Histories and exact test metrics
  final_report.md            Complete academic report
scripts/                     Preparation, training, evaluation, inference CLIs
src/deepface_analytics/
  data/                      Validation, loading, transforms, face alignment
  models/                    Baseline, residual, and transfer architectures
  training/                  Task-specific training loops
  evaluation/                Metrics and figures
  explainability/            Grad-CAM
  inference_service.py       Shared five-model inference service
tests/                       Dataset, model, training, and integration tests
```

## Key reports

- [Complete academic report](reports/final_report.md)
- [Executive summary](reports/executive_summary.md)
- [Final model summary](reports/final_model_summary.md)
- [System architecture](docs/system_architecture.md)
- [Presentation outline](docs/presentation_outline.md)
- [Live-demo script](docs/demo_script.md)
- [Submission checklist](docs/submission_checklist.md)

## Limitations and ethics

Performance can change with demographic distribution, camera domain, pose,
lighting, resolution, and occlusion. FER2013 expression labels are ambiguous.
Age has material individual error. UTKFace supplies binary labels that do not
represent gender diversity or identity. CelebA glasses training used a
documented balanced 10,000-image subset.

Do not use this project for medical assessment, hiring, education access,
insurance, surveillance, policing, identity recognition, or other high-stakes
decisions. Uploaded images are processed in memory and are not intentionally
retained by the application.

## Acknowledgements

This project uses FER2013, UTKFace, a supplied binary face-mask dataset, and
CelebA. Their original creators and licenses should be acknowledged in any
redistribution or publication. Model development uses PyTorch, Torchvision,
facenet-pytorch/MTCNN, scikit-learn, Pillow, OpenCV, and Streamlit.

See the [references section](reports/final_report.md#references) for primary
papers and dataset sources.

