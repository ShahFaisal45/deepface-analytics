# Presentation Asset Inventory

Inventory created before deck construction. All used raster files were opened
successfully with Pillow.

## Assets used in the main deck

| Repository asset | Slides | Purpose |
|---|---|---|
| `reports/figures/fer2013/sample_images.png` | 4, 6 | FER source samples and preprocessing context |
| `reports/figures/utkface/sample_images.png` | 4 | UTKFace samples |
| `reports/figures/mask/representative_samples.png` | 4, 6 | Mask samples and RGB variation |
| `reports/figures/glasses/representative_samples.png` | 4 | CelebA glasses samples |
| `reports/figures/emotion/resnet18_transfer_gradcam.png` | 1, 14, 17 | Title/final visual and emotion Grad-CAM |
| `reports/figures/emotion/resnet18_transfer_confusion_matrix_normalized.png` | 12 | Emotion class analysis |
| `reports/figures/emotion/resnet18_transfer_per_class_f1.png` | 12 | Per-class emotion F1 |
| `reports/figures/emotion/resnet18_transfer_macro_f1.png` | 12 | Validation macro-F1 history |
| `reports/figures/mask/mask_resnet18_normalized_confusion_matrix.png` | 13 | Mask error analysis |
| `reports/figures/mask/mask_resnet18_roc_curve.png` | 13 | Mask ranking performance |
| `reports/figures/glasses/glasses_resnet18_subset_precision_recall_curve.png` | 13 | Rare-class performance |
| `reports/figures/glasses/class_percentages.png` | 13 | CelebA imbalance |
| `reports/figures/age_gender/gender_resnet18_gradcam.png` | 14 | Gender-label Grad-CAM |
| `reports/figures/mask/mask_resnet18_gradcam_with_mask.png` | 14 | Mask Grad-CAM |
| `reports/figures/glasses/glasses_resnet18_subset_gradcam_glasses.png` | 14 | Eyeglasses Grad-CAM |
| `reports/inference/cli_smoke_annotated.png` | 15 | Verified fallback inference output |

There are **16 unique repository visuals** in the main presentation. Repeated
use of one image does not count as a new asset.

## Assets used only in appendices

| Asset | Slide |
|---|---:|
| `reports/figures/fer2013/duplicate_analysis.png` | 18 |
| `reports/figures/glasses/duplicate_analysis.png` | 18 |

Total unique repository visuals across the complete deck: **18**.

## Useful available assets not placed in the main deck

- FER2013: class distribution, pixel distribution, missing-value report,
  correct/incorrect prediction grids, loss and accuracy curves.
- UTKFace: age distribution, gender distribution, invalid-image chart, age
  prediction/error plots, gender loss/F1/confusion figures.
- Mask: class/split/image-size distributions, correct/incorrect grids, loss
  and F1 histories, both-class Grad-CAM images.
- CelebA: class/split/image-size distributions, low-contrast examples,
  confidence histograms, ROC curve, confusion matrices, false-positive and
  false-negative grids.

## Generated editable visuals

The PowerPoint generator creates these as native editable shapes:

- Slide 3: end-to-end inference workflow.
- Slide 5: data-quality and leakage-prevention workflow.
- Slide 7: experiment progression ladder.
- Slide 8: baseline CNN and ResNet-18 diagrams.
- Slide 11: three paired classifier charts plus one age-MAE comparison.

No synthetic result image or model output was generated.

## Missing screenshots

No Streamlit screenshot existed during generation. Slide 15 therefore contains
an explicit placeholder. Capture:

1. `reports/figures/final/streamlit_overview.png`
2. `reports/figures/final/streamlit_face_results.png`

Use a licensed multi-face image, 1920×1080 display resolution, and browser
zoom of 90–100%. Rerun:

```powershell
.\.venv\Scripts\python.exe scripts\generate_final_presentation.py
```

The first screenshot is automatically inserted when present. The second is a
backup/demo asset and can be added manually or in a future generator update.

