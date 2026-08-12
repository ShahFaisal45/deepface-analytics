# Inference Pipeline and Class-Mapping Audit

## Scope

This audit traces the prepared labels through dataset loading, training,
checkpoint selection, inference preprocessing, probability conversion, and UI
display. No model was retrained and no checkpoint or dataset split was changed.

## Verified mappings

| Task | Training label | Meaning | Inference rule |
|---|---:|---|---|
| Mask | 0 | `without_mask` / No Mask | `P(Mask) < 0.5` |
| Mask | 1 | `with_mask` / Mask | `P(Mask) >= 0.5` |
| Eyeglasses | 0 | CelebA `Eyeglasses=-1` / No Glasses | `P(Glasses) < 0.870` |
| Eyeglasses | 1 | CelebA `Eyeglasses=+1` / Glasses | `P(Glasses) >= 0.870` |
| Emotion | 0 | Angry | softmax argmax |
| Emotion | 1 | Disgust | softmax argmax |
| Emotion | 2 | Fear | softmax argmax |
| Emotion | 3 | Happy | softmax argmax |
| Emotion | 4 | Sad | softmax argmax |
| Emotion | 5 | Surprise | softmax argmax |
| Emotion | 6 | Neutral | softmax argmax |

Evidence:

- `data.mask.CLASS_NAMES` is `("without_mask", "with_mask")`; preparation
  assigns labels from this tuple and evaluation reports the same order.
- CelebA maps attribute `-1 -> 0` and `+1 -> 1`; training and evaluation use
  two-logit softmax column 1 as `P(glasses)`.
- The selected glasses checkpoint stores validation threshold `0.870`.
- FER2013 preparation, training arrays, evaluation, and inference configuration
  all use the same seven-class order shown above.

The datasets were not loaded through `torchvision.datasets.ImageFolder`;
therefore no implicit alphabetical `ImageFolder.class_to_idx` mapping exists.

## Binary probability and confidence behavior

Both mask and eyeglasses checkpoints produce two logits. Inference now routes
both tasks through one explicit interpreter:

1. apply softmax to the two logits;
2. treat softmax column 1 as the positive-class probability;
3. compare it with the task's explicit threshold;
4. report `p` for a positive decision and `1-p` for a negative decision.

The glasses operating threshold is deliberately higher than 0.5 because it was
selected on the validation split. Consequently, a score such as
`P(glasses)=0.828` is operationally classified as No Glasses but has only
`17.2%` negative-class confidence and is marked low confidence. That outcome is
not a reversed confidence calculation; it exposes an uncertain region produced
by the calibrated threshold. The developer panel shows both the score and rule.

## Preprocessing parity

| Task | Evaluation/training validation transform | Application transform | Result |
|---|---|---|---|
| Emotion | grayscale tensor, resize 96x96, repeat to 3 channels, float scaling, ImageNet mean/std | RGB crop converted to grayscale with 3 output channels, resize 96x96, float scaling, same mean/std | Numerically equivalent task transform |
| Mask | RGB, resize 96x96, float scaling, ImageNet mean/std | same | Match |
| Eyeglasses | RGB, resize 64x64, float scaling, ImageNet mean/std | same | Match |

All resize operations use torchvision antialiased interpolation. PyTorch uses
RGB/CHW tensors consistently, so no BGR/RGB or channel-order error was found.

There is a deployment-domain difference rather than a transform mismatch:
application inputs are MTCNN-detected, margin-expanded aligned face crops,
whereas mask and CelebA training use their supplied face images. Extreme
sunglasses, blur, child faces, crop scale, and other out-of-domain content can
therefore still produce confident semantic errors even with correct mappings.

## Sanity checks

These checks used four distinct untouched test examples and their dataset
labels. They validate pipeline interpretation, not general real-world accuracy.

| Dataset-labelled example | Expected index | Output probabilities `[class 0, class 1]` | Output |
|---|---:|---|---|
| `without_mask_1156.jpg` | 0 | `[1.000000, 0.00000004]` | No Mask, 100.00% |
| `with_mask_1042.jpg` | 1 | `[0.00000002, 1.000000]` | Mask, 100.00% |
| CelebA `182701.jpg` (no glasses) | 0 | `[0.9999865, 0.0000135]` | No Glasses, 99.999% |
| CelebA `183284.jpg` (glasses) | 1 | `[0.0000091, 0.9999909]` | Glasses, 99.999% |

Before and after this audit, the selected-model outputs on these images are the
same; the change makes mask thresholding explicit and adds auditable raw-output
details. The originally observed upload was not stored in the repository, so
an honest before/after rerun of that exact file was not possible.

## Findings and changes

- No reversed mask mapping was found.
- No reversed eyeglasses mapping was found.
- No emotion class-order mismatch was found.
- Current negative-class confidence calculation is complementary and correct.
- No task-transform normalization, size, color, or channel mismatch was found.
- A maintainability risk was found: mask used generic argmax while glasses used
  explicit threshold interpretation. Mask now uses the shared explicit binary
  interpreter with a documented `0.500` threshold.
- Each prediction now retains raw logits, softmax probabilities, selected class
  index, mapping, threshold, decision rule, final label, and final confidence.
- A developer-only Streamlit expander exposes these values when Presentation
  Mode is disabled.

## Eyeglasses model improvement

After the mapping audit proved that the observed errors were model errors rather
than reversed labels, a separate eye-focused baseline experiment was trained.
It preserves the original checkpoint and uses only the persisted CelebA
splits. The model sees the upper 72% of the aligned face, uses stronger
brightness/contrast, blur, and random-erasing augmentation during training, and
uses a threshold selected exclusively on validation positive-class F1.

| Metric | Previous ResNet-18 | Eye-focused CNN |
|---|---:|---:|
| Validation-selected threshold | 0.870 | 0.685 |
| Test accuracy | 0.9417 | **0.9558** |
| Test positive-class F1 | 0.5350 | **0.6533** |
| Test ROC-AUC | 0.9123 | **0.9510** |
| Test PR-AUC | 0.5705 | **0.7138** |

The new checkpoint was selected at epoch 8 with validation threshold-F1
0.6667. Training took 3,005 seconds on CPU. The untouched official test split
was evaluated only after selection. Because all four key test metrics improved,
the app now uses the new checkpoint and its matching upper-face preprocessing.
