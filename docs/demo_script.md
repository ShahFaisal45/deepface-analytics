# DeepFace Analytics — 3–5 Minute Live Demo Script

## Before the presentation

1. Activate the virtual environment.
2. Confirm all five selected checkpoints exist.
3. Launch Streamlit:

   ```powershell
   .\.venv\Scripts\streamlit.exe run app\main.py
   ```

4. Keep one consented, local JPG/PNG ready. Prefer an image with two visible,
   reasonably large faces for the multi-face demonstration.
5. Open the “Models, limitations & ethics” tab once so it is cached in the
   browser.

## 0:00–0:30 — Introduce the application

**Action:** Show the Streamlit title and information banner.

**Say:**

> DeepFace Analytics integrates five independently trained PyTorch models.
> It detects every sufficiently large face and predicts visible expression,
> estimated age, the binary UTKFace source label, mask status, and eyeglasses.
> The terms are deliberately careful: age is an estimate and visible
> expression is not a person's verified internal emotion.

## 0:30–1:00 — Upload an image

**Action:** Open “Upload image,” choose the prepared local image, and show the
original preview.

**Say:**

> The app accepts JPG, JPEG, and PNG images. Nothing is intentionally retained
> by the application. One click processes all detected faces. The five models
> are cached as a Streamlit resource, so they load once rather than once per
> face.

**Action:** Click **Analyze uploaded image**.

## 1:00–1:40 — Explain detection and alignment

**Action:** Point to the annotated image and face boxes.

**Say:**

> MTCNN returns a bounding box, confidence, and facial landmarks. The system
> aligns the eyes and nose, rejects crops smaller than 40 pixels, and keeps all
> drawing within image boundaries. If no valid face is found, it returns a
> clear message instead of a prediction.

> Every accepted face is analyzed in the same user action. The short overlay
> shows the face number, expression class, and approximate age; the cards below
> contain the full output.

## 1:40–2:40 — Interpret one result card

**Action:** Use Face 1’s card.

**Say:**

> Emotion is a seven-class softmax from FER2013. It is an appearance-based
> category, not a mental-state reading. Age is a bounded regression estimate
> between 0 and 116 years. The gender result reproduces UTKFace's binary source
> labels and is not verified identity.

> Mask and glasses are independent binary classifiers. Glasses uses a
> validation-selected threshold of 0.870 because CelebA has a rare positive
> class. The threshold was never tuned on test data.

**Action:** Expand “Raw classification probabilities.”

**Say:**

> The app does not hide raw probabilities. A confidence below 60 percent is
> marked as low confidence, but even a high probability is not a guarantee of
> correctness.

## 2:40–3:20 — Show model evidence

**Action:** Open “Models, limitations & ethics.”

**Say:**

> These are the actual held-out results. Emotion achieved 0.4800 accuracy and
> 0.4050 macro-F1. Age MAE was 7.981 years. The gender-label model achieved
> 0.8641 F1, mask 0.9786 F1, and glasses 0.5350 positive-class F1 at threshold
> 0.870.

> These metrics come from different datasets and are not directly comparable.
> Accuracy is especially misleading for glasses, so ROC-AUC and PR-AUC are also
> reported.

## 3:20–4:10 — Explain limitations responsibly

**Action:** Point to the limitations list.

**Say:**

> The datasets contain demographic, capture-condition, and labeling biases.
> Pose, lighting, resolution, and occlusion can change predictions. The glasses
> model used a documented balanced 10,000-image training subset. The system
> performs no identity recognition and must not be used for medical, hiring,
> surveillance, policing, or other high-stakes decisions.

## 4:10–4:40 — Close with reproducibility

**Action:** Mention the CLI and downloadable result.

**Say:**

> The annotated image can be downloaded. The same inference service is exposed
> through a CLI that writes structured JSON. The repository includes all data
> validation reports, training histories, test metrics, Grad-CAM figures,
> tests, and reproduction commands. This makes the demonstration traceable
> back to its experimental evidence.

## Backup plan

If Streamlit cannot launch during the presentation:

1. Show `reports/inference/cli_smoke_annotated.png`.
2. Open `reports/inference/cli_smoke_predictions.json`.
3. Run:

   ```powershell
   .\.venv\Scripts\python.exe scripts\infer_image.py <image-path> `
     --output-image reports\inference\demo.png `
     --output-json reports\inference\demo.json
   ```

