# DeepFace Analytics — Final Inference Architecture

## Scope

The final system performs face detection and five independent, task-specific
predictions for every valid face: appearance-based emotion, estimated age,
UTKFace dataset gender class, mask status, and eyeglasses status. It does not
perform identity recognition or infer unsupported personal characteristics.

## Runtime flow

```mermaid
flowchart LR
    A[Input image<br/>upload, camera, or CLI] --> B[MTCNN detection<br/>boxes, confidence, landmarks]
    B --> C[Landmark alignment<br/>boundary and size validation]
    C --> D[Per-face aligned crop]
    D --> E1[Grayscale → 3 channels<br/>96×96 ImageNet normalization]
    D --> E2[RGB 96×96<br/>ImageNet normalization]
    D --> E3[RGB 96×96<br/>ImageNet normalization]
    D --> E4[RGB 96×96<br/>ImageNet normalization]
    D --> E5[RGB 64×64<br/>ImageNet normalization]
    E1 --> M1[Emotion ResNet-18<br/>7-class softmax]
    E2 --> M2[Age ResNet-18<br/>bounded regression]
    E3 --> M3[Gender-label ResNet-18<br/>2-class softmax]
    E4 --> M4[Mask ResNet-18<br/>2-class softmax]
    E5 --> M5[Glasses ResNet-18<br/>P(glasses) ≥ 0.870]
    M1 --> P[Structured face prediction]
    M2 --> P
    M3 --> P
    M4 --> P
    M5 --> P
    P --> O1[Annotated image]
    P --> O2[Result cards / table]
    P --> O3[CLI JSON]
```

## Components

- `configs/inference.yaml` is the single source of runtime paths, input shapes,
  normalization, class mappings, thresholds, and face acceptance rules.
- `MultiModelInferenceService` validates and loads all selected checkpoints
  once, chooses CPU or CUDA automatically, and keeps every model in evaluation
  mode.
- `FacePreprocessor` uses MTCNN for detection and facial landmarks, then aligns
  both eyes and the nose with an affine transform.
- Task-specific transforms prevent accidental shared preprocessing.
- `FacePrediction` and `ClassificationPrediction` provide serializable,
  structured outputs.
- `annotate_image` clamps all drawing operations to image boundaries.
- Streamlit caches the inference service with `st.cache_resource`.
- The CLI uses exactly the same service and annotation function as Streamlit.

## Checkpoint compatibility

Each checkpoint must exist, contain `model_state`, and load with
`strict=True` into its task-specific architecture. No ImageNet download is
required at inference because the complete trained state is loaded locally.

## Performance and memory

Five ResNet-18 models are held in memory once. Per-face transforms and forward
passes run under `torch.inference_mode()`. The application does not load any
training dataset. Streamlit processes a still image in one user action; no
real-time performance claim is made.

## Failure behavior

- Missing or incompatible checkpoints produce actionable errors.
- No detected valid face returns an empty result without failing.
- Faces smaller than 40×40 pixels are rejected.
- Boxes and annotations are clamped to source-image boundaries.
- Classification confidence below 0.60 is marked as low confidence while raw
  probabilities remain available.

