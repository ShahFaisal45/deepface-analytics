# Sprint 13 UTKFace Audit

The persisted `samples.csv` and all train/validation/test assignments are unchanged. Inputs are pre-aligned UTKFace crops; MTCNN is not used during training and is used only by final application inference.

## Age groups

| age_group | test | train | validation |
| --- | ---: | ---: | ---: |
| 0-5 | 352 | 1,653 | 345 |
| 6-12 | 163 | 714 | 157 |
| 13-19 | 167 | 814 | 179 |
| 20-39 | 1,751 | 8,169 | 1,751 |
| 40-59 | 671 | 3,126 | 669 |
| 60+ | 394 | 1,843 | 396 |

## Gender source labels

| gender | test | train | validation |
| --- | ---: | ---: | ---: |
| 0 | 1,829 | 8,527 | 1,828 |
| 1 | 1,669 | 7,792 | 1,669 |

## Crop audit

- Unique stored dimensions: `[{'width': 200, 'height': 200}]`
- All retained inputs are 200×200 aligned face crops.
- Current selected ResNet-18 training resized them to 96×96.
- Sprint 13 candidates use the existing 96×96 size for a fair, CPU-feasible
  comparison; robustness improvements come from sampling, augmentation, loss,
  architecture, and calibration rather than increased resolution.
- Robust training adds blur, random erasing, and simulated eye occlusion.
- Validation and normal test transforms remain deterministic.
- A deterministic synthetic eye-occlusion test is reported separately and is never used for selection.

## Audit conclusion

Ages 6–12 and 13–19 are the rarest training groups. WeightedRandomSampler therefore samples inverse to age-group frequency. The gender labels are only mildly imbalanced, so inverse-frequency class weights are retained.
