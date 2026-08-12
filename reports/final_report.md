# DeepFace Analytics
## Multi-Task Facial Attribute Recognition Using Deep Learning

**Final Academic Project Report**  
**Programme:** University Deep Learning Project  
**Framework:** PyTorch  
**Submission:** Final repository, trained checkpoints, reports, and Streamlit demonstration  
**Date:** July 2026  
**Author:** _[Student name]_  
**Supervisor / Professor:** _[Name]_  
**University:** _[University name]_

---

## Abstract

DeepFace Analytics is an academic computer-vision system that detects and
aligns one or more faces and produces five independent predictions:
appearance-based facial expression, exact-age estimate, binary
dataset-defined gender class, face-mask status, and eyeglasses status. The
project was designed as a sequence of reproducible experiments rather than a
single opaque application. Four datasets were independently validated and
prepared: FER2013, UTKFace, a binary face-mask dataset, and CelebA. The work
includes exploratory data analysis (EDA), integrity checks, exact-duplicate
detection, leakage prevention, training-only augmentation, conventional CNN
baselines, a custom residual CNN, ImageNet-pretrained ResNet-18 transfer
learning, validation-based model selection, task-appropriate metrics,
Grad-CAM explanations, and a shared inference service exposed through
Streamlit and a command-line interface.

The selected emotion ResNet-18 achieved 0.4800 accuracy and 0.4050 macro-F1 on
FER2013. The selected UTKFace models achieved age MAE 7.981 years, RMSE 11.077,
and R² 0.6890, and gender-label accuracy 0.8691, F1 0.8641, and ROC-AUC
0.9471. The mask ResNet-18 achieved accuracy 0.9788, F1 0.9786, and ROC-AUC
0.9972. The CelebA eyeglasses ResNet-18, using a validation-selected threshold
of 0.870, achieved accuracy 0.9417, positive-class F1 0.5350, ROC-AUC 0.9123,
and PR-AUC 0.5705. These figures come from different datasets and distinct
held-out test partitions and are therefore **not directly comparable**.

The final contribution is a complete, inspectable academic pipeline that
connects dataset quality, model design, evaluation, explainability, and
responsible deployment while explicitly documenting uncertainty, dataset
bias, and prohibited high-stakes uses.

## 1. Introduction

Facial images contain visible signals that can support several computer-vision
tasks. A single face crop may be used to classify an expression category,
estimate age, reproduce dataset-provided binary labels, or recognize visible
objects such as masks and eyeglasses. These tasks are related through their
input modality, but they differ in label semantics, dataset distributions,
preprocessing, loss functions, evaluation metrics, and ethical implications.

This project investigates them as five task-specific learning problems joined
only at inference time. This avoids the scientifically weak assumption that
unrelated datasets and labels can be merged into one homogeneous training set.
Each module has its own validated data pipeline, experiments, selected
checkpoint, and held-out test evaluation. A common inference layer detects and
aligns faces, applies the exact transform associated with each trained model,
and aggregates results without combining unrelated probabilities.

## 2. Motivation

The project was motivated by three goals. First, it demonstrates a complete
deep-learning lifecycle rather than model training alone: data inspection,
cleaning, reproducible splitting, baseline comparison, explainability, and
application integration. Second, it tests whether transfer learning provides
practical advantages over smaller CNNs on limited CPU hardware. Third, it
creates a responsible demonstration whose terminology does not overstate what
facial models can know. In particular, expression classification is described
as appearance-based, age is explicitly an estimate, and UTKFace gender output
is described as a dataset source label rather than verified identity.

## 3. Research Objectives

1. Build reliable data-preparation pipelines for four heterogeneous facial
   datasets.
2. Prevent exact-duplicate leakage between training, validation, and test.
3. Establish conventional CNN baselines before applying transfer learning.
4. Compare baseline, residual, and ResNet-18 models with task-appropriate
   metrics.
5. Select checkpoints using validation data only.
6. Address severe class imbalance without tuning against test data.
7. explain selected models with Grad-CAM.
8. Integrate all five predictions in a multi-face Streamlit and CLI system.
9. Document limitations, uncertainty, reproducibility, and ethical boundaries.

## 4. Research Questions

- **RQ1:** How does ImageNet-pretrained ResNet-18 compare with smaller
  task-specific CNN baselines for the selected facial tasks?
- **RQ2:** How strongly do data imbalance and label ambiguity affect metrics
  beyond accuracy?
- **RQ3:** Can exact hashing and split-aware exclusion remove measurable
  duplicate leakage from common downloaded datasets?
- **RQ4:** Can one inference application preserve five different training
  transforms and label semantics without treating the tasks as one joint
  probability space?
- **RQ5:** Do Grad-CAM maps provide useful qualitative evidence about the image
  regions influencing selected predictions?

## 5. Project Scope

The implemented scope includes still-image face detection and alignment,
multi-face analysis, five predictions, raw classification probabilities,
annotated output, Grad-CAM examples, a Streamlit application, and CLI JSON.
The project does not perform identity recognition and does not infer race,
ethnicity, health, personality, attractiveness, criminality, or intent. It
does not claim real-time performance. It is not intended for medical, hiring,
surveillance, policing, access-control, or other high-stakes decisions.

## 6. System Overview

The repository is organized into dataset preparation, models, training,
evaluation, explainability, and inference modules. Training modules are
separate because the datasets differ. The final service loads five
validation-selected ResNet-18 checkpoints once, applies MTCNN face detection
and landmark alignment, and then branches into task-specific transforms.

| Component | Responsibility | Main artifact |
|---|---|---|
| FER2013 pipeline | Emotion validation, EDA, splitting, loading | `data/processed/fer2013/` |
| UTKFace pipeline | Filename labels, age/gender EDA and splits | `data/processed/utkface/` |
| Mask pipeline | Binary classes, deduplication, stratified splits | `data/processed/mask/` |
| CelebA pipeline | Attribute/partition matching and glasses subset | `data/processed/glasses/` |
| Model modules | Baseline, residual, and ResNet-18 definitions | `src/deepface_analytics/models/` |
| Training modules | Losses, early stopping, histories, checkpoints | `src/deepface_analytics/training/` |
| Evaluation | Metrics, plots, reports, comparisons | `reports/metrics/`, `reports/figures/` |
| Explainability | Final-convolution Grad-CAM | task figure directories |
| Inference service | Five-model structured multi-face prediction | `inference_service.py` |
| User interfaces | Streamlit and CLI | `app/main.py`, `scripts/infer_image.py` |

## 7. Related Work and Background

FER2013 was introduced through the 2013 representation-learning challenge and
remains difficult because its 48×48 grayscale faces contain class imbalance,
ambiguous expressions, and uncontrolled variation [1]. UTKFace provides more
than 20,000 in-the-wild face images with ages spanning 0–116 and dataset
annotations suitable for age estimation and binary-label classification [2].
CelebA was introduced for face-attribute prediction and contains approximately
200,000 images with 40 binary attributes, including `Eyeglasses` [3].

Convolutional neural networks learn spatial filters directly from pixels.
Batch normalization stabilizes activations, ReLU introduces non-linearity, and
pooling progressively reduces resolution. Residual learning adds shortcut
connections so deeper networks can optimize residual functions instead of
entire transformations [4]. This project uses ResNet-18 because it provides a
strong, relatively compact transfer-learning backbone. ImageNet-pretrained
weights provide general visual features before task-specific fine-tuning.

MTCNN jointly addresses face detection and landmark localization through a
cascaded multi-task design [5]. Here it supplies face boxes, confidence, and
landmarks used to align eyes and nose. Grad-CAM uses gradients flowing into a
late convolutional layer to create a coarse, class-discriminative localization
map [6]. It supports qualitative inspection but does not prove causal reasoning
or model fairness.

## 8. Datasets

### 8.1 FER2013

The archive contained the official CSV representation with `emotion`,
`pixels`, and `Usage`. After integrity and leakage handling, 35,293 samples
remained: 28,709 training, 3,309 validation, and 3,275 test images. There were
no malformed pixel rows. Exact hashing found 1,516 duplicate groups; 557 groups
originally spanned official partitions, and 594 occurrences were excluded so
zero duplicate hashes remained across splits. Labels were angry, disgust,
fear, happy, sad, surprise, and neutral. Disgust was especially rare.

![FER2013 class distribution](figures/fer2013/class_distribution.png)

*Figure 1. FER2013 class distribution. The figure demonstrates why overall
accuracy alone is insufficient and why macro-F1 and class-aware loss handling
were required.*

### 8.2 UTKFace

UTKFace labels were parsed from
`age_gender_race_timestamp.jpg`; race was deliberately ignored. The validated
collection contained 23,314 unique samples after excluding four invalid images
and 390 duplicate occurrences from 375 groups. The split contained 16,319
training, 3,497 validation, and 3,498 test images. Ages ranged from 1 to 116,
with mean 33.25 and median 29. The source label encoded 0 as male and 1 as
female; this report retains that terminology and does not equate it with
verified gender identity.

![UTKFace age distribution](figures/utkface/age_distribution.png)

*Figure 2. UTKFace age distribution. The uneven age coverage helps explain why
exact-age regression is more difficult at sparsely represented ages.*

### 8.3 Face Mask Dataset

The archive contained `data/with_mask/` and `data/without_mask/` without
official partitions. All 7,553 images decoded successfully. Exact hashing found
269 duplicate groups and excluded 307 duplicate occurrences, leaving 7,246
unique images: 3,528 with mask and 3,718 without mask. A seed-42 stratified
70/15/15 split produced 5,072 training, 1,087 validation, and 1,087 test
images. Deduplication occurred before splitting, leaving zero leakage.

![Mask representative samples](figures/mask/representative_samples.png)

*Figure 3. Representative mask images. The grid illustrates variation in face
appearance, mask design, pose, and background across the binary classes.*

### 8.4 CelebA

CelebA discovery found 202,599 aligned JPEGs,
`list_attr_celeba.csv`, and `list_eval_partition.csv`. Only `Eyeglasses` was
used, mapping -1 to No Glasses and 1 to Glasses. Every annotation and partition
row matched an image; no corrupt, orphan, missing, or unsupported image was
found. Exact hashes found 130 groups and excluded 131 duplicate occurrences.
Thirty-seven groups crossed official partitions; deterministic exclusion
reduced remaining leakage to zero while retaining original partition
assignments for all retained images.

The retained data contained 189,277 no-glasses and 13,191 glasses images.
Training labels had a 14.465:1 imbalance. Full CPU training was impractical, so
the recorded experiments used a seed-42 balanced subset of 5,000 positive and
5,000 negative training images. The complete retained validation (19,839) and
test (19,942) sets preserved their natural prevalence. This is explicitly a
subset experiment, not full-CelebA training.

![CelebA class percentages](figures/glasses/class_percentages.png)

*Figure 4. CelebA eyeglasses percentages. The rare positive class motivates
PR-AUC, positive-class F1, threshold calibration, and balanced training
sampling.*

## 9. Data Validation and Cleaning

ZIP archives were tested for CRC errors and path traversal before safe
extraction. Image-based datasets were opened with Pillow verification followed
by actual RGB decoding. FER2013 pixel strings were checked for expected length
and numeric validity. UTKFace filenames were validated against the official
label pattern and age range. CelebA annotations and partitions were joined
one-to-one by image identifier.

Every exclusion was persisted with a reason. Raw files were not silently
rewritten. Processed CSV/JSON artifacts record paths, labels, dimensions,
hashes, splits, and subset membership, making the preparation decisions
auditable.

## 10. Duplicate Detection and Leakage Prevention

Exact duplicate detection used SHA-256 hashes. For decoded sources where
format-level differences could conceal equivalent pixels, hashes were based on
consistent image content; for CelebA’s standardized aligned JPEGs, exact file
hashes were used. Duplicate handling preceded newly generated splits.

When official splits already existed, a deterministic priority retained one
copy and excluded cross-partition repetitions without reassigning retained
images. The final prepared datasets reported zero remaining exact-duplicate
leakage. This step is important because a repeated test image can inflate
generalization estimates even when labels are correct.

![FER2013 duplicate analysis](figures/fer2013/duplicate_analysis.png)

*Figure 5. FER2013 duplicate analysis. Duplicate groups and cross-partition
occurrences were measured rather than assumed absent.*

## 11. Exploratory Data Analysis

EDA was generated before modeling and saved as reproducible figures and
Markdown summaries. It covered class and split distributions, representative
images, missing/invalid samples, pixel statistics, image dimensions, age and
gender-label distributions, and duplicate structure. CelebA additionally
included low-contrast cases selected without model predictions. These figures
guided normalization, imbalance treatment, augmentation strength, and metric
selection.

## 12. Preprocessing

- **Emotion:** decoded to one-channel 48×48 for conventional CNNs. ResNet-18
  resized to 96×96, repeated grayscale into three channels, and used ImageNet
  normalization.
- **Age and gender label:** RGB conversion, configurable resize (96×96 for
  selected models), floating-point scaling, and ImageNet normalization.
- **Mask:** RGB conversion, 96×96 selected-model input, and ImageNet
  normalization.
- **Eyeglasses:** RGB conversion, 64×64 selected-model input, and ImageNet
  normalization.
- **Inference:** MTCNN supplies multiple boxes and five landmarks. Eyes and nose
  are aligned by affine transformation. Crops below 40×40 are rejected.

Validation and test transforms were deterministic and contained no random
augmentation.

## 13. Data Augmentation

Training-only augmentation used mild, label-preserving transformations:
horizontal flips, small rotations, translation, limited scaling, and modest
brightness/contrast changes where appropriate. FER2013 experiments included a
controlled baseline ablation with and without augmentation. CelebA deliberately
excluded aggressive random erasing because it could obscure the defining eye
region. Augmentation was never applied to validation or test data.

## 14. Model Architectures

### 14.1 Baseline CNNs

Baseline classifiers used repeated blocks of convolution, batch normalization,
ReLU, max pooling, and dropout, followed by an adaptive or fully connected
head. They were intentionally compact and established whether more complex
architectures produced meaningful gains. Age used a single bounded regression
output; binary tasks used two logits.

### 14.2 Custom Residual CNN

The emotion residual model used learned residual blocks with shortcut
connections, progressive downsampling, adaptive pooling, dropout, and a
seven-class head. It tested residual learning without pretrained ImageNet
features. Its performance was weaker than both the strongest simple baseline
and ResNet-18 in the completed CPU-constrained experiment.

### 14.3 ResNet-18 Transfer Learning

For each task, an official ImageNet-pretrained ResNet-18 replaced its final
classification layer with a task-specific head. Transfer training began with a
frozen backbone and trainable head. The final residual block (`layer4`) was
then unfrozen and fine-tuned using a lower learning rate. The age head returned
a bounded scalar; emotion returned seven logits; gender label, mask, and
eyeglasses returned two logits.

## 15. Training Methodology

All experiments used seed 42, deterministic algorithms where supported,
AdamW, weight decay, learning-rate scheduling, early stopping, and persistent
epoch histories. Conservative image sizes, batch sizes, worker settings, and
thread counts supported Windows CPU execution. Best and last checkpoints were
saved. Resume functionality was provided for the later task modules.

No test metric participated in hyperparameter, checkpoint, or threshold
selection. A selected checkpoint was evaluated once on its untouched test
split.

## 16. Class Imbalance Handling

FER2013 used weighted cross-entropy because rare classes—especially Disgust—
would otherwise contribute very little to the objective. Mask class weights
were disabled because the measured imbalance ratio was only approximately
1.054, below the configured justification threshold. CelebA used balanced
training sampling: 5,000 glasses and 5,000 no-glasses examples chosen from
training only. The full validation and test distributions remained imbalanced,
so PR-AUC and positive-class recall/F1 were emphasized. UTKFace stratification
combined source gender label and age bins to preserve distributions.

## 17. Validation-Based Checkpoint Selection

Emotion checkpoints were selected by validation macro-F1. Gender, mask, and
eyeglasses classifiers used validation positive/task F1. Age used the negative
validation MAE score, equivalent to minimizing MAE. This preserves the test
set as a final generalization estimate and prevents choosing a model because
it happened to perform well on test data.

## 18. Eyeglasses Threshold Selection

The balanced training subset changes the model’s effective class prior relative
to natural CelebA prevalence. Therefore a 0.5 softmax threshold produced high
positive recall but many false positives. Candidate thresholds from 0.05 to
0.95 were evaluated on validation predictions only. The selected ResNet-18
operating threshold was 0.870. This fixed threshold was then applied once to
test probabilities and is centralized in `configs/inference.yaml`.

![Eyeglasses precision-recall curve](figures/glasses/glasses_resnet18_subset_precision_recall_curve.png)

*Figure 6. ResNet-18 precision-recall curve for eyeglasses. It highlights the
trade-off between detecting more rare positive cases and avoiding false
positives.*

## 19. Evaluation Metrics

Classification tasks used accuracy, balanced accuracy, precision, recall,
positive or macro-F1, weighted F1, confusion matrices, and classification
reports. Binary tasks additionally used ROC-AUC; eyeglasses used PR-AUC and
specificity because the positive class was rare. Age regression used mean
absolute error (MAE), root mean squared error (RMSE), and coefficient of
determination (R²).

Accuracy answers how often predictions are correct but may hide poor minority
performance. Macro-F1 weights classes equally. PR-AUC focuses on positive-class
retrieval under imbalance. MAE is directly interpretable in years; RMSE
penalizes large age errors more strongly.

## 20. Results

### 20.1 Consolidated Selected-Model Results

| Task | Dataset | Selected model | Final held-out metrics |
|---|---|---|---|
| Emotion | FER2013 | ResNet-18 transfer | Accuracy **0.4800**; macro-F1 **0.4050** |
| Age | UTKFace | ResNet-18 transfer | MAE **7.981 years**; RMSE **11.077**; R² **0.6890** |
| Dataset gender label | UTKFace | ResNet-18 transfer | Accuracy **0.8691**; F1 **0.8641**; ROC-AUC **0.9471** |
| Mask | Face Mask Dataset | ResNet-18 transfer | Accuracy **0.9788**; F1 **0.9786**; ROC-AUC **0.9972** |
| Eyeglasses | CelebA retained official test; threshold 0.870 | ResNet-18 subset experiment | Accuracy **0.9417**; positive F1 **0.5350**; ROC-AUC **0.9123**; PR-AUC **0.5705** |

**The rows use different datasets, labels, distributions, split sizes, and
metrics. They are not directly comparable and must not be interpreted as one
multi-task benchmark.**

### 20.2 Emotion

ResNet-18 obtained test accuracy 0.4800 and macro-F1 0.4050. It was selected at
validation macro-F1 0.4081. The non-augmented baseline was close (accuracy
0.4730; macro-F1 0.4019), while augmentation reduced the baseline result in
this short run. The custom residual CNN achieved macro-F1 0.2324. Per-class
performance varied strongly: Happy F1 was approximately 0.7090 while Disgust
F1 was approximately 0.1860, consistent with imbalance and ambiguity.

![Emotion confusion matrix](figures/emotion/resnet18_transfer_confusion_matrix_normalized.png)

*Figure 7. Normalized FER2013 confusion matrix. It shows that expression
recognition is the weakest and most class-dependent task in the project.*

### 20.3 Age and Gender Label

Age ResNet-18 improved substantially over the baseline: MAE decreased from
11.7196 to 7.9814 years, RMSE from 15.7203 to 11.0775, and R² increased from
0.3737 to 0.6890. Gender-label ResNet-18 achieved accuracy 0.8691, F1 0.8641,
and ROC-AUC 0.9471, compared with baseline accuracy 0.7430 and F1 0.7706.

![Age predictions](figures/age_gender/age_resnet18_predictions.png)

*Figure 8. ResNet-18 predicted versus true age. Deviations from the ideal
relationship illustrate why individual estimates must be reported with
caution despite positive aggregate R².*

![Gender-label confusion matrix](figures/age_gender/gender_resnet18_confusion_matrix.png)

*Figure 9. UTKFace gender-label confusion matrix. This evaluates reproduction
of binary source labels, not a person's verified gender identity.*

### 20.4 Mask

Mask ResNet-18 clearly improved over the baseline. The baseline achieved
accuracy 0.9098 and F1 0.9058; ResNet-18 achieved accuracy 0.9788, F1 0.9786,
balanced accuracy 0.9793, and ROC-AUC 0.9972. Its test confusion matrix
contained 21 false positives and 2 false negatives among 1,087 samples.

![Mask confusion matrix](figures/mask/mask_resnet18_confusion_matrix.png)

*Figure 10. Mask ResNet-18 confusion matrix. The small off-diagonal counts
support the strong balanced accuracy and ROC-AUC.*

### 20.5 Eyeglasses

At the selected 0.870 threshold, glasses ResNet-18 achieved accuracy 0.9417,
positive precision 0.5515, positive recall 0.5194, positive F1 0.5350, ROC-AUC
0.9123, PR-AUC 0.5705, and specificity 0.9708. At the default 0.5 threshold,
recall was 0.8377 but precision only 0.2449, demonstrating why accuracy and a
fixed default threshold were insufficient. The baseline had slightly higher
default-threshold validation F1, while ResNet-18 produced the strongest
selected-threshold test F1 and ranking metrics. This distinction is reported
rather than hidden.

![Eyeglasses confusion matrix](figures/glasses/glasses_resnet18_subset_confusion_matrix.png)

*Figure 11. Eyeglasses ResNet-18 confusion matrix at threshold 0.870. The model
favours specificity while retaining approximately half of positive examples.*

## 21. Model Comparison

Across age, gender label, mask, and the final selected eyeglasses operating
point, pretrained ResNet-18 features offered strong improvements or stronger
ranking performance. Emotion was more nuanced: ResNet-18 led validation
macro-F1 and final metrics, but the simple non-augmented baseline was close.
This indicates that better architectures cannot remove label ambiguity,
low-resolution information loss, or class imbalance. The custom residual
emotion model also demonstrates that residual connections alone do not
guarantee improvement without sufficient optimization and data.

## 22. Grad-CAM Explainability

Grad-CAM was generated for selected supported CNNs. It backpropagates a target
score into the final convolutional feature map, weights feature channels by
their gradients, and overlays the positive localization map on the source
image. Emotion maps support inspection of facial regions; gender-label maps
provide a qualitative sanity check; mask maps should emphasize the lower face;
eyeglasses maps should emphasize the eye region.

![Emotion Grad-CAM](figures/emotion/resnet18_transfer_gradcam.png)

*Figure 12. Emotion ResNet-18 Grad-CAM examples. The visualization indicates
where the network found evidence but does not prove that the reasoning is
correct or unbiased.*

![Mask Grad-CAM with mask](figures/mask/mask_resnet18_gradcam_with_mask.png)

*Figure 13. Mask ResNet-18 Grad-CAM for the positive class. Attention near the
covered lower face is qualitatively consistent with the task.*

![Eyeglasses Grad-CAM](figures/glasses/glasses_resnet18_subset_gradcam_glasses.png)

*Figure 14. Eyeglasses ResNet-18 Grad-CAM. The map provides a qualitative check
that the eye region contributes to the positive prediction.*

Grad-CAM is not an accuracy metric, causal explanation, or fairness audit.
Diffuse or background-focused maps may reveal shortcuts, but apparently
plausible maps do not certify a trustworthy decision.

## 23. Final Inference Architecture

The runtime uses MTCNN to return boxes, confidence, and landmarks for all
accepted faces. Eye and nose landmarks are aligned to canonical positions.
Each face then enters five independent branches:

1. grayscale→three-channel 96×96 emotion transform;
2. RGB 96×96 age transform;
3. RGB 96×96 gender-label transform;
4. RGB 96×96 mask transform;
5. RGB 64×64 eyeglasses transform.

All models are loaded strictly from the selected local checkpoints, moved to
CPU or CUDA automatically, placed in evaluation mode, cached once in
Streamlit, and executed under `torch.inference_mode()`. Structured outputs
contain boxes, detection confidence, estimated age, labels, confidence, and
raw probability dictionaries. Probabilities from unrelated tasks are not
combined.

![CLI annotated output](inference/cli_smoke_annotated.png)

*Figure 15. Real CLI smoke-test output using all five checkpoints. The concise
overlay remains within image boundaries; full structured results are stored in
JSON.*

## 24. Streamlit Application

The application supports JPG/JPEG/PNG upload and still-image camera capture.
One explicit action processes all faces, displays an annotated image, allows
download, and creates a result card for each face. Cards show detector
confidence, appearance-based emotion, estimated age, dataset gender class,
mask, and eyeglasses. Classification confidence below 0.60 is marked as low
confidence without hiding probabilities. A model-information section reports
the actual task-specific metrics and an ethics section explains prohibited
uses. Continuous webcam video was intentionally excluded because stable
still-frame behavior is more appropriate for Streamlit and available CPU
hardware.

## 25. Limitations

- FER2013 labels are ambiguous, low resolution, and imbalanced; emotion results
  are modest and must not be interpreted as internal-state detection.
- Age MAE 7.981 years is an aggregate. Individual errors can be much larger,
  especially for underrepresented ages.
- UTKFace binary labels do not represent the diversity or self-identification
  of gender.
- Mask and glasses results may deteriorate under unusual mask styles,
  transparent lenses, glare, occlusion, profile pose, poor lighting, and low
  resolution.
- CelebA training used a balanced 10,000-image subset rather than the full
  training partition.
- Metrics measure in-dataset generalization, not robustness across domains or
  demographic groups.
- Grad-CAM is coarse and qualitative.
- Five ResNet-18 models require significant CPU memory and do not provide
  claimed real-time performance.

## 26. Ethical Considerations

Facial analysis can affect privacy and produce unequal errors across groups.
Dataset labels are socially and technically limited. This system avoids
identity recognition and does not retain uploads intentionally, but deployment
outside an academic demonstration would still require consent, security,
fairness evaluation, regulatory review, and a valid purpose.

The system must not be used for medical assessment, hiring, admissions,
insurance, surveillance, policing, access control, or other high-stakes
decisions. Emotion output must not be used to infer honesty, intent, mental
health, or personality. Gender-label output must not be treated as identity.
Confidence is not a guarantee of correctness; neural networks can be
confidently wrong.

## 27. Conclusion

DeepFace Analytics demonstrates a complete academic deep-learning workflow
across five facial tasks. Its strongest contribution is not a single headline
metric but the connection between rigorous data preparation, baseline
experiments, transfer learning, leakage prevention, task-specific evaluation,
Grad-CAM inspection, and a shared inference application. Repository artifacts
verify every reported result. Transfer learning was effective for age,
gender-label, and mask prediction and produced strong eyeglasses ranking
metrics, while emotion remained difficult. The final application preserves the
different semantics and preprocessing of all five models and communicates
uncertainty and limitations directly to the user.

## 28. Future Work

1. Evaluate cross-dataset and demographic subgroup performance.
2. Replace binary gender-label prediction with a more appropriate project
   scope or remove it from sensitive deployments.
3. Improve facial-expression training with stronger annotations,
   label-smoothing studies, modern augmentation, and larger affect datasets.
4. Train glasses on the full CelebA training partition using GPU resources.
5. Investigate ordinal age regression or uncertainty intervals.
6. Calibrate all classification probabilities on validation data.
7. Compare lightweight backbones for lower-memory inference.
8. Add batched face inference and measured latency benchmarks.
9. Conduct systematic failure-case and Grad-CAM shortcut analysis.
10. Package user-approved example screenshots and a reproducible release ZIP.

## References

1. I. J. Goodfellow et al., “Challenges in Representation Learning: A Report
   on Three Machine Learning Contests,” 2013.
   [arXiv:1307.0414](https://arxiv.org/abs/1307.0414).
2. Z. Zhang, Y. Song, and H. Qi, “Age Progression/Regression by Conditional
   Adversarial Autoencoder,” CVPR 2017; dataset resource:
   [UTKFace](https://susanqq.github.io/UTKFace/).
3. Z. Liu, P. Luo, X. Wang, and X. Tang, “Deep Learning Face Attributes in the
   Wild,” ICCV 2015, DOI
   [10.1109/ICCV.2015.425](https://doi.org/10.1109/ICCV.2015.425).
4. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image
   Recognition,” CVPR 2016, DOI
   [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
5. K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, “Joint Face Detection and Alignment
   Using Multi-task Cascaded Convolutional Networks,” IEEE Signal Processing
   Letters, 2016. [arXiv:1604.02878](https://arxiv.org/abs/1604.02878).
6. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks
   via Gradient-Based Localization,” ICCV 2017, DOI
   [10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).
7. PyTorch Contributors, “Torchvision ResNet-18,”
   [official documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18).
8. Streamlit, “Streamlit Documentation,”
   [official documentation](https://docs.streamlit.io/).

## Appendix A: Reproduction Commands

### Environment and validation

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts app tests
.\.venv\Scripts\python.exe -m pip check
```

### Dataset preparation

```powershell
.\.venv\Scripts\python.exe scripts\prepare_fer2013.py
.\.venv\Scripts\python.exe scripts\prepare_utkface.py
.\.venv\Scripts\python.exe scripts\prepare_mask.py
.\.venv\Scripts\python.exe scripts\prepare_celeba_glasses.py
```

### Completed experiment reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_emotion_experiment.py --config configs\emotion\resnet18.yaml
.\.venv\Scripts\python.exe scripts\run_age_gender_experiment.py --config configs\age_gender\age_resnet18.yaml
.\.venv\Scripts\python.exe scripts\run_age_gender_experiment.py --config configs\age_gender\gender_resnet18.yaml
.\.venv\Scripts\python.exe scripts\run_mask_experiment.py --config configs\mask\resnet18.yaml
.\.venv\Scripts\python.exe scripts\run_glasses_experiment.py --config configs\glasses\resnet18.yaml
```

Training commands are included for reproducibility only; Sprint 8 did not
retrain any model.

### Streamlit

```powershell
.\.venv\Scripts\streamlit.exe run app\main.py
```

### CLI inference

```powershell
.\.venv\Scripts\python.exe scripts\infer_image.py path\to\image.jpg `
  --output-image reports\inference\annotated.png `
  --output-json reports\inference\predictions.json
```

## Appendix B: Evidence Artifacts

- Dataset summaries: `reports/*dataset_summary.md`
- Model comparisons: `reports/*model_comparison.md`
- Exact metrics: `reports/metrics/`
- Training histories: `reports/metrics/*/*history.json`
- Figures: `reports/figures/`
- Final model table: `reports/final_model_summary.md`
- Inference architecture: `docs/system_architecture.md`

