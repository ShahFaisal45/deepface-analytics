# DeepFace Analytics — Speaker Notes

## Timing overview

| Slide | Time | Cumulative |
|---:|---:|---:|
| 1 | 0:35 | 0:35 |
| 2 | 0:55 | 1:30 |
| 3 | 1:10 | 2:40 |
| 4 | 1:15 | 3:55 |
| 5 | 1:05 | 5:00 |
| 6 | 0:55 | 5:55 |
| 7 | 0:55 | 6:50 |
| 8 | 1:15 | 8:05 |
| 9 | 1:05 | 9:10 |
| 10 | 1:20 | 10:30 |
| 11 | 1:15 | 11:45 |
| 12 | 1:15 | 13:00 |
| 13 | 1:20 | 14:20 |
| 14 | 0:55 | 15:15 |
| 15 | 2:15 | 17:30 |
| 16 | 1:05 | 18:35 |
| 17 | 0:35 | **19:10** |

Target main-presentation duration: **19 minutes 10 seconds**. Appendix slides
are not presented unless requested.

## Slide 1 — DeepFace Analytics (0:35)

**Main message:** Introduce a complete coding project spanning five facial
analysis tasks.

**Say:** “Our project is DeepFace Analytics. It detects one or more faces and
produces five independent outputs: facial-expression appearance, estimated
age, the binary gender label defined by UTKFace, mask status, and eyeglasses.
The project includes the complete pipeline from dataset validation through
PyTorch training, evaluation, explainability, and a Streamlit application.”

**Technical detail off-slide:** “Multi-task” describes integrated inference;
the models were not jointly trained because no shared dataset provides all
five labels.

**Transition:** “The reason for combining these tasks was to move beyond the
usual single-classifier classroom project.”

**Likely question:** Is this one multi-output neural network?  
**Answer:** No. It is a shared detection/alignment stage followed by five
task-specific selected models. This preserves the correct dataset and
preprocessing assumptions for every task.

## Slide 2 — Motivation and objective (0:55)

**Main message:** The project integrates five observable outputs while
respecting their different semantics.

**Say:** “A face can contain several visible attributes, but most course
projects solve only one. We wanted an application that demonstrates five
different deep-learning problem types: multiclass classification, regression,
and binary classification. The central obstacle was data: no single public
dataset contains trustworthy emotion, age, gender-label, mask, and glasses
annotations together.”

**Technical detail off-slide:** Emotion is appearance-based, age is an
estimate, and UTKFace gender is a source-dataset label—not verified identity.

**Transition:** “That dataset constraint directly determined the system
architecture.”

**Likely question:** Why not merge the four datasets?  
**Answer:** They do not share subjects or missing-label conventions. Merging
them would create an ill-defined training objective and dataset-specific
shortcuts.

## Slide 3 — System workflow (1:10)

**Main message:** Detection is shared; prediction branches are independent.

**Say:** “The user supplies an upload or camera frame. MTCNN returns boxes,
confidence, and five facial landmarks. We align and crop every accepted face.
The crop then branches into five exact preprocessing paths. Four selected
models use 96-pixel input, while glasses uses 64 pixels; emotion converts
grayscale to three channels. The service aggregates labels, probabilities,
confidence, uncertainty flags, boxes, and estimated age into Streamlit cards
or CLI JSON.”

**Technical detail off-slide:** Detection threshold is 0.90, minimum face size
is 40 pixels, aligned crop is 224 pixels, and the general uncertainty warning
threshold is 0.60.

**Transition:** “Each model branch originates from a different prepared
dataset.”

**Likely question:** Why use MTCNN?  
**Answer:** It provides both multi-face detection and landmarks needed for
alignment in one established implementation.

## Slide 4 — Dataset portfolio (1:15)

**Main message:** Four heterogeneous datasets support the five tasks.

**Say:** “FER2013 supplies 48-by-48 grayscale emotion faces. UTKFace supplies
age and a binary source label. The face-mask archive supplies two visual
classes. CelebA supplies the Eyeglasses attribute. The slide distinguishes
original candidates from retained unique samples. CelebA training used a
balanced seed-42 subset of 5,000 positive and 5,000 negative samples because
full training was impractical on the available two-core CPU; complete natural
validation and test partitions remained unchanged.”

**Technical detail off-slide:** CelebA retained 189,277 no-glasses and 13,191
glasses records. UTKFace ages span 1–116.

**Transition:** “Before building loaders, we treated each downloaded archive
as untrusted input.”

**Likely question:** Does subset training invalidate the glasses test?  
**Answer:** No, but it limits the claim. The model is explicitly reported as a
subset-training experiment and evaluated on the complete retained official
test partition.

## Slide 5 — Data quality and leakage prevention (1:05)

**Main message:** The project went beyond simply loading Kaggle data.

**Say:** “Every archive passed CRC and safe-path checks. We parsed labels,
decoded images or FER pixel rows, detected corrupt entries, and hashed content
with SHA-256. Duplicates were removed before new splitting. Official
partitions were preserved where available. FER2013 excluded 594 duplicate
occurrences, UTKFace contained 375 duplicate groups and four invalid entries,
and mask contained 269 duplicate groups. Final exact-hash leakage was zero.”

**Technical detail off-slide:** FER initially had 557 duplicate groups crossing
official splits. Deterministic priority retained one copy without moving
retained records to another official split.

**Transition:** “After the records were trustworthy, we applied transforms
specific to each input domain.”

**Likely question:** Does SHA-256 find near duplicates?  
**Answer:** No. It proves exact duplication only. Perceptual hashing or
embedding-based near-duplicate detection is future work.

## Slide 6 — Preprocessing and augmentation (0:55)

**Main message:** Training transformations are controlled and never leak into
validation or test.

**Say:** “The pipeline converts images to the required color space, aligns
faces for inference, resizes to the model input, scales tensors, and applies
the correct normalization. Training-only augmentation includes mild flips,
rotation, translation, scaling, and limited brightness or contrast where
appropriate. Validation and test transforms are deterministic.”

**Technical detail off-slide:** ImageNet normalization is used for transfer
models. FER has a controlled baseline ablation with and without augmentation;
the short augmented run performed worse, so we report that honestly.

**Transition:** “The experiments then progressed from simple models to
transfer learning.”

**Likely question:** Why avoid random erasing for glasses?  
**Answer:** It could erase the eye region that defines the label and create
semantically incorrect training examples.

## Slide 7 — Model development strategy (0:55)

**Main message:** Complexity was added through controlled experiments.

**Say:** “A small conventional CNN established an academic reference. FER2013
then tested augmentation and a custom residual architecture. Finally,
ImageNet-pretrained ResNet-18 supplied transferable visual features. Best
checkpoints were selected using validation macro-F1, binary F1, or age MAE.
Test data was evaluated only after selection.”

**Technical detail off-slide:** Best and last checkpoints and epoch histories
were persisted; later task modules support resume.

**Transition:** “These two architecture families share design principles but
have very different feature capacity.”

**Likely question:** Why no ResNet-50 or EfficientNet?  
**Answer:** The project prioritized scientifically complete CPU-feasible
experiments over unfinished extra architectures.

## Slide 8 — Model architectures (1:15)

**Main message:** The diagrams reflect the actual source implementation.

**Say:** “The baseline has three convolutional blocks with batch normalization,
ReLU, and pooling, progressing through 32, 64, and 128 channels. Its head uses
dropout and task-specific output. The transfer model replaces ResNet-18’s
ImageNet classification head. We first train only the new head at learning
rate 0.001, then unfreeze layer4 at 0.0001. Emotion outputs seven logits;
binary tasks output two; age outputs a scalar bounded by sigmoid times 116.”

**Technical detail off-slide:** Selected sizes are emotion/age/gender/mask
96×96 and glasses 64×64. Grad-CAM targets the last `layer4` convolution.

**Transition:** “Both architectures were trained under the same disciplined
selection protocol.”

**Likely question:** Why repeat emotion grayscale into three channels?  
**Answer:** The pretrained ResNet-18 stem expects three channels; repetition
preserves grayscale content while reusing pretrained filters.

## Slide 9 — Training and evaluation methodology (1:05)

**Main message:** Losses, selection metrics, and evaluation match each task.

**Say:** “All experiments use seed 42, AdamW, weight decay, cosine scheduling,
dropout, and early stopping. FER uses weighted cross-entropy because Disgust is
rare. Mask weighting is disabled because its imbalance ratio is only 1.054,
below the declared 1.5 threshold. Age uses Smooth L1 with beta five.
Classification evaluation includes F1, balanced accuracy, confusion matrices,
and ROC-AUC; glasses additionally needs PR-AUC. Age uses MAE, RMSE, and R
squared.”

**Technical detail off-slide:** Emotion selection uses macro-F1; binary
selection uses F1; age minimizes validation MAE. The glasses operating
threshold is also selected exclusively on validation predictions.

**Transition:** “With that protocol fixed, these are the final held-out
results.”

**Likely question:** Why macro-F1 for emotion?  
**Answer:** It gives each of the seven classes equal weight despite severe
support imbalance.

## Slide 10 — Overall final results (1:20)

**Main message:** Results must be interpreted by task and dataset.

**Say:** “Mask is the strongest within-dataset classifier at 97.88% accuracy
and 0.9972 ROC-AUC. Gender source-label prediction reaches 86.91% accuracy.
Age has a mean absolute error of 7.981 years. Emotion is the hardest task at
48% accuracy and 0.405 macro-F1. Glasses has high accuracy, but positive F1 is
only 0.535 because positives are rare. These numbers are not directly
comparable because every task uses a different dataset and metric meaning.”

**Technical detail off-slide:** Glasses threshold is 0.870; its ROC-AUC is
0.9123 and PR-AUC is 0.5705.

**Transition:** “The stronger claim is not cross-task ranking—it is the
controlled comparison against each baseline.”

**Likely question:** Why is glasses accuracy misleading?  
**Answer:** About 93.5% of the test set is negative, so a model can achieve
high accuracy while missing or falsely predicting many positives.

## Slide 11 — Baseline versus transfer learning (1:15)

**Main message:** Pretrained ResNet-18 improves all selected task outcomes.

**Say:** “Gender improves from 0.7430 to 0.8691 accuracy. Age MAE drops from
11.720 to 7.981 years. Mask accuracy improves from 0.9098 to 0.9788.
Eyeglasses improvements are smaller but consistent at the selected operating
threshold: accuracy 0.9386 to 0.9417, positive F1 0.5185 to 0.5350, and
ROC-AUC 0.9074 to 0.9123.”

**Technical detail off-slide:** The glasses baseline had higher default-0.5
validation F1, while ResNet-18 had stronger validation-calibrated test and
ranking metrics. Do not claim unanimous selection superiority.

**Transition:** “The task where transfer learning did not solve the core data
difficulty was emotion.”

**Likely question:** Are these improvements statistically significant?  
**Answer:** No confidence intervals or repeated-seed tests were completed, so
the project reports observed held-out differences rather than significance.

## Slide 12 — Emotion analysis (1:15)

**Main message:** FER2013 remains difficult and the result is reported without
exaggeration.

**Say:** “ResNet-18 was the strongest tested model by validation macro-F1, with
48% test accuracy and 0.405 macro-F1. The normalized matrix and per-class F1
show uneven performance. FER images are only 48-by-48 grayscale, expression
categories overlap visually, labels can be noisy, and the CPU budget allowed
only a short two-stage transfer experiment.”

**Technical detail off-slide:** The no-augmentation baseline reached 0.4019
test macro-F1, close to ResNet-18. The custom residual run was weaker and
likely undertrained relative to capacity.

**Transition:** “Mask and glasses show the opposite lesson: label visibility
and prevalence strongly shape evaluation.”

**Likely question:** Is 48% good?  
**Answer:** It is modest and should be described as such. The value is useful
because the experiment, imbalance handling, and held-out evaluation are
transparent.

## Slide 13 — Mask and eyeglasses analysis (1:20)

**Main message:** Separability and imbalance produce very different metric
profiles.

**Say:** “Mask has strong class separation. Its selected confusion matrix is
537 true negatives, 21 false positives, two false negatives, and 527 true
positives. Glasses is severely imbalanced. Therefore accuracy is secondary to
positive F1 and PR-AUC. A validation sweep from 0.05 to 0.95 selected threshold
0.870; that fixed threshold was then applied once to test.”

**Technical detail off-slide:** At threshold 0.5, glasses recall is high but
precision is only 0.2449. At 0.870, precision becomes 0.5515 and recall 0.5194.
ROC-AUC and PR-AUC are threshold-independent ranking measures.

**Transition:** “Beyond metrics, we inspected spatial evidence with Grad-CAM.”

**Likely question:** Why optimize F1 rather than accuracy for the threshold?  
**Answer:** F1 balances positive precision and recall and is less dominated by
the majority negative class.

## Slide 14 — Grad-CAM explainability (0:55)

**Main message:** Grad-CAM is useful qualitative inspection, not proof.

**Say:** “Grad-CAM weights the last convolutional feature maps by target
gradients. These are real repository outputs for emotion, gender source label,
mask, and glasses. Plausible focus near the lower face or eye region increases
confidence in the implementation, but the maps do not establish causality,
fairness, or robustness.”

**Technical detail off-slide:** ResNet-18 uses `layer4[-1].conv2` as the target
layer.

**Transition:** “The selected checkpoints are finally exposed through one
interactive application.”

**Likely question:** Can Grad-CAM explain age?  
**Answer:** The completed report focuses Grad-CAM on supported classification
outputs. Regression explainability would require a separately validated
interpretation strategy.

## Slide 15 — Final application and demo (2:15)

**Main message:** Demonstrate the complete pipeline, not every UI feature.

**Live demo flow:**

1. Before presenting, run
   `.\.venv\Scripts\streamlit.exe run app\main.py`.
2. Upload a licensed image containing two clear, front-facing faces.
3. Select **Analyze image**.
4. Point out the boxes and that every face gets its own result card.
5. Briefly read one face’s expression, estimated age, dataset gender label,
   mask, glasses, and confidence.
6. Mention the uncertainty flag and download/display annotated output.

**Say during processing:** “Models are cached once; inference runs in
evaluation mode. The common detector supplies aligned crops, and every model
receives its exact training-compatible preprocessing.”

**Backup plan:** If startup or inference fails, use the two prepared Streamlit
screenshots and the verified CLI image. Explain the same flow without waiting
for the application.

**Screenshot capture instructions:** Use browser zoom 90–100% and a
1920×1080 display. Capture (1) the uploaded image plus annotated result and
(2) the prediction cards/confidence view. Save them as:

- `reports/figures/final/streamlit_overview.png`
- `reports/figures/final/streamlit_face_results.png`

Then rerun `scripts/generate_final_presentation.py`.

**Transition:** “A working demo does not remove the project’s ethical and
technical limitations.”

**Likely question:** Does the application store images?  
**Answer:** Images are processed in memory and are not intentionally persisted
by the app; users must still consider the host environment and privacy.

## Slide 16 — Limitations, ethics, and future work (1:05)

**Main message:** Outputs are estimates and the system is not suitable for
high-stakes use.

**Say:** “Limitations include label noise, domain shift, emotion ambiguity,
limited compute, and the latency of five independent models. The outputs are
estimates—not objective facts. UTKFace’s binary field does not represent
gender diversity or verified identity. Images raise privacy and consent
concerns. Future work includes better emotion data, probability calibration,
subgroup evaluation, compression, and video inference.”

**Technical detail off-slide:** No external-domain, demographic subgroup, or
formal probability-calibration evaluation was completed.

**Transition:** “Within those boundaries, the project achieves its intended
course goals.”

**Likely question:** Would you deploy this for hiring or surveillance?  
**Answer:** No. The documentation explicitly prohibits high-stakes decisions,
identity recognition, and surveillance use.

## Slide 17 — Conclusion and questions (0:35)

**Main message:** Close with the complete technical contribution.

**Say:** “In summary, we validated and cleaned four heterogeneous datasets,
compared baseline and transfer-learning approaches for five tasks, and
integrated the strongest completed models into one multi-face application.
The main contribution is the full evidence-driven pipeline from data quality
to deployment. Thank you—we welcome your questions.”

**Likely question:** What is the single most important lesson?  
**Answer:** Model metrics are only credible when dataset integrity, leakage
prevention, validation-only selection, and task-appropriate evaluation are
handled correctly.

## Presenter split

Recommended even split:

- **Presenter 1:** Slides 1–8, approximately 8:05.
- **Presenter 2:** Slides 9–17, approximately 11:05 including the demo.

Alternative skills-based split:

- Data/modelling presenter: Slides 1–2 and 4–14.
- Deployment presenter: Slides 3 and 15–17.

For a more even live workload, Presenter 1 can operate the demo while
Presenter 2 narrates Slide 15.

