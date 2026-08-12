# DeepFace Analytics — Final Presentation Content

This file is the editable content map for
`docs/deepface_analytics_final_presentation.pptx`. The deck contains 17 main
slides and four appendix slides.

## Main presentation

| # | Slide | On-slide content | Principal visual |
|---:|---|---|---|
| 1 | DeepFace Analytics | Subtitle, five tasks, student/course placeholders | FER2013 Grad-CAM strip |
| 2 | One face. Five observable predictions. | Motivation, five outputs, central dataset challenge | Five task badges |
| 3 | From image to five-model inference | Input → MTCNN → alignment → five branches → output | Editable workflow diagram |
| 4 | Four datasets form the task portfolio | FER2013, UTKFace, Mask, CelebA verified counts | Four real sample grids |
| 5 | Data quality before model quality | Archive, parsing, decoding, SHA-256, split protection | Editable integrity pipeline and audit cards |
| 6 | Preprocessing is task-specific | Alignment, resizing, normalization, training-only augmentation | Real FER2013 and mask samples |
| 7 | Model development: controlled progression | Baseline → augmentation → residual → ResNet-18 → validation selection | Editable experiment ladder |
| 8 | Architectures implemented | Baseline CNN and ResNet-18 transfer architecture; exact input sizes | Two editable architecture diagrams |
| 9 | Training and evaluation protocol | AdamW, cosine scheduler, losses, early stopping, classification/regression metrics | Two-column methodology dashboard |
| 10 | Held-out results across five tasks | Exact selected-model metrics | Five metric cards |
| 11 | Baseline vs transfer learning | Gender, age, mask, and glasses verified comparisons | Four editable comparison charts |
| 12 | Emotion: the hardest task | Accuracy 48.00%, macro-F1 0.4050, limitations | Confusion matrix, per-class F1, macro-F1 curve |
| 13 | Mask is separable; glasses is imbalanced | Mask and glasses metrics and threshold explanation | Mask matrix/ROC, glasses PR/class balance |
| 14 | Grad-CAM | Emotion, gender label, mask, glasses | Four real Grad-CAM artifacts |
| 15 | Final application | Two-minute live-demo flow; screenshot placeholder | Placeholder plus verified CLI output |
| 16 | Responsible interpretation and next steps | Limitations, ethics, future work | Three-column visual |
| 17 | What we delivered | Four datasets, five tasks, one application; questions | Final Grad-CAM system visual |

## Appendix

| # | Slide | Purpose |
|---:|---|---|
| 18 | Dataset splits and integrity | Support questions about data counts, exclusions, and leakage |
| 19 | Key hyperparameters | Support questions about optimization, learning rates, and selection |
| 20 | Repository validation | Show test/import/dependency evidence |
| 21 | Likely technical questions | Rapid-answer preparation for the examiner |

## Verified headline metrics

| Task | Result |
|---|---|
| Emotion | Accuracy 0.4800; macro-F1 0.4050 |
| Gender source label | Accuracy 0.8691; F1 0.8641; ROC-AUC 0.9471 |
| Age | MAE 7.981 years; RMSE 11.077; R² 0.6890 |
| Mask | Accuracy 0.9788; F1 0.9786; ROC-AUC 0.9972 |
| Eyeglasses at 0.870 | Accuracy 0.9417; positive F1 0.5350; ROC-AUC 0.9123; PR-AUC 0.5705 |

Metrics come from different datasets and are not a cross-task leaderboard.

## Regeneration

```powershell
.\.venv\Scripts\python.exe scripts\generate_final_presentation.py
```

If `reports/figures/final/streamlit_overview.png` exists, the generator places
it automatically on Slide 15. Otherwise the clearly labelled placeholder is
retained.

