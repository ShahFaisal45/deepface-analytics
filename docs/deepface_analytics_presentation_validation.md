# DeepFace Analytics Presentation Validation

## Deliverable checks

| Check | Result |
|---|---|
| Editable PowerPoint generated | Passed |
| Output path | `docs/deepface_analytics_final_presentation.pptx` |
| Main slides | 17 |
| Appendix slides | 4 |
| Total slides | 21 |
| Layout | 16:9 widescreen |
| Planned duration | 19 minutes 10 seconds |
| Speaker notes document | Present for all 17 main slides |
| Metrics traced to repository | Passed |
| Existing asset paths | Passed |
| Fabricated results/screenshots | None |
| Remaining placeholders | Student/course details and one Streamlit slide |

## Metric verification

| Task | PowerPoint value | Repository source |
|---|---|---|
| Emotion | Accuracy .4800; macro-F1 .4050 | `reports/metrics/emotion/resnet18_transfer_test_metrics.json` |
| Gender | Accuracy .8691; F1 .8641; AUC .9471 | `reports/metrics/age_gender/gender_resnet18_test_metrics.json` |
| Age | MAE 7.981; RMSE 11.077; R² .6890 | `reports/metrics/age_gender/age_resnet18_test_metrics.json` |
| Mask | Accuracy .9788; F1 .9786; AUC .9972 | `reports/metrics/mask/mask_resnet18_test_metrics.json` |
| Glasses | Threshold .870; accuracy .9417; F1 .5350; AUC .9123; PR-AUC .5705 | `reports/metrics/glasses/glasses_resnet18_subset_test_metrics.json` |

## Visual checks

- The generator preserves image aspect ratios.
- All slide titles use a consistent top position.
- Normal body text is 15–20 pt; captions/secondary labels are 8–13 pt.
- No external or remote image is used.
- Metric types with different meanings are separated.
- Age MAE is not charted on an accuracy axis.
- The glasses slide pairs accuracy with F1/PR-AUC context.
- Confusion matrices and curves are existing saved artifacts.

## Streamlit placeholder

Slide 15 intentionally retains one large screenshot placeholder because no
Streamlit screenshot exists in the repository. This is not an invented
application view. Exact capture and regeneration instructions are provided in
the speaker notes and asset inventory.

## Regeneration and structural validation

```powershell
.\.venv\Scripts\python.exe scripts\generate_final_presentation.py
.\.venv\Scripts\python.exe -c "from pptx import Presentation; p=Presentation('docs/deepface_analytics_final_presentation.pptx'); print(len(p.slides), p.slide_width/p.slide_height)"
```

## Manual visual validation

Automated rendering was attempted conceptually, but neither Microsoft
PowerPoint (`POWERPNT.EXE`) nor LibreOffice (`soffice.exe`) is installed or
discoverable in this environment. The OOXML package was therefore validated
structurally rather than rendered to slide images. A final visual pass in
PowerPoint remains mandatory.

After opening in Microsoft PowerPoint:

1. Check every slide at 100% zoom.
2. Confirm the theme fonts resolve to Aptos.
3. Confirm no text wraps differently on the presentation computer.
4. Run Slide Show mode and rehearse the 19:10 timing.
5. Replace title placeholders.
6. Capture and insert the Streamlit screenshot.
7. Test hyperlinks and the backup demo.

The deck should not be marked submission-final until the screenshot and
personal details are filled.

## Final automated validation results

- PPTX ZIP integrity: passed; no corrupt archive member.
- Reopen with `python-pptx`: passed.
- File size: 6,170,785 bytes.
- Slide count: 21.
- Slide ratio: 1.7777 (16:9).
- Placed pictures: 22 instances.
- Speaker-note sections: 17/17 main slides.
- Headline metric comparisons against JSON: passed for all five tasks.
- `pytest`: 33 passed.
- `compileall`: passed for `src`, `scripts`, `app`, and `tests`.
- Package imports: passed.
- Script imports: 19 passed.
- Streamlit import: passed; bare-mode context warnings only.
- `pip check`: no broken requirements.
- PowerPoint/LibreOffice rendering: unavailable locally; manual check required.
