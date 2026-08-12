"""Presentation-ready Streamlit interface for five-task facial inference."""

from __future__ import annotations

import logging
from html import escape
from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
import yaml
from PIL import Image, UnidentifiedImageError

from deepface_analytics.inference_service import (
    FacePrediction,
    MultiModelInferenceService,
    annotate_image,
)

LOGGER = logging.getLogger("deepface_analytics.streamlit")
CONFIG_PATH = Path("configs/inference.yaml")
DISPLAY_MAX_SIZE = (500, 520)

st.set_page_config(
    page_title="DeepFaceX",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles(presentation_mode: bool) -> None:
    """Apply restrained responsive styling without changing Streamlit behavior."""
    # Streamlit's fixed toolbar overlays content when the top offset is too small.
    # Keep the hero compact internally, but position it safely below that toolbar.
    compact = "4.25rem" if presentation_mode else "4.75rem"
    signature_opacity = "0.25" if presentation_mode else "0.15"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: #f5f7fb;
            color: #172033;
        }}
        .block-container {{
            max-width: 1440px;
            padding-top: {compact};
            padding-bottom: 2.5rem;
        }}
        [data-testid="stSidebar"] {{
            background: #eef3f8;
            border-right: 1px solid #dce5ee;
        }}
        .dfa-header {{
            background: #ffffff;
            border: 1px solid #dfe7ef;
            border-left: 5px solid #168fa3;
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 39, 64, 0.06);
        }}
        .dfa-header h1 {{
            color: #102a43;
            font-size: 2.15rem;
            line-height: 1.15;
            margin: 0;
        }}
        .dfa-kicker {{
            color: #168fa3;
            font-size: 0.83rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }}
        .dfa-subtitle {{
            color: #52677d;
            font-size: 1rem;
            margin: 0.55rem 0 0;
        }}
        .dfa-card, .dfa-empty, .dfa-face-title {{
            background: #ffffff;
            border: 1px solid #dfe7ef;
            border-radius: 13px;
            box-shadow: 0 3px 12px rgba(15, 39, 64, 0.05);
        }}
        .dfa-card {{
            padding: 1rem 1.1rem;
            margin: 0.15rem 0 0.8rem;
        }}
        .dfa-empty {{
            text-align: center;
            padding: 2.5rem 1.2rem;
            color: #52677d;
        }}
        .dfa-empty strong {{
            display: block;
            color: #102a43;
            font-size: 1.15rem;
            margin-bottom: 0.5rem;
        }}
        .dfa-face-title {{
            border-left: 4px solid #168fa3;
            padding: 0.7rem 0.9rem;
            margin: 0.3rem 0 0.7rem;
        }}
        .dfa-face-title strong {{
            color: #102a43;
            font-size: 1.05rem;
        }}
        .dfa-muted {{
            color: #60758a;
            font-size: 0.87rem;
        }}
        [data-testid="stMetric"] {{
            background: #f8fafc;
            border: 1px solid #e1e8f0;
            border-radius: 11px;
            padding: 0.7rem 0.8rem;
            min-height: 104px;
        }}
        [data-testid="stMetricLabel"] {{
            color: #52677d;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.25rem;
            color: #102a43;
        }}
        .stButton > button[kind="primary"] {{
            border-radius: 10px;
            font-weight: 700;
            min-height: 2.75rem;
            box-shadow: 0 3px 10px rgba(22, 143, 163, 0.18);
        }}
        [data-testid="stFileUploader"] {{
            background: #ffffff;
            border-radius: 12px;
        }}
        [data-testid="stImage"] img {{
            border-radius: 12px;
            box-shadow: 0 4px 14px rgba(15, 39, 64, 0.08);
        }}
        @media (max-width: 900px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 4.25rem;
            }}
            .dfa-header h1 {{ font-size: 1.75rem; }}
        }}
        .dfx-hero {{
            position: relative;
            overflow: hidden;
            background: #ffffff;
            border: 1px solid #dfe7ef;
            border-radius: 18px;
            padding: 0.9rem 1.5rem 0.85rem;
            margin: 0 auto 1rem;
            box-shadow: 0 4px 14px rgba(15, 39, 64, 0.06);
            text-align: center;
        }}
        .dfx-hero::before {{
            content: "";
            position: absolute;
            top: 0; left: 32%; right: 32%; height: 4px;
            background: #168fa3;
        }}
        .dfx-brand-row {{
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.75rem;
        }}
        .dfx-mark {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.35rem;
            height: 2.35rem;
            border: 1px solid #7fc3cf;
            border-radius: 10px;
            color: #116f80;
            background: #eef9fb;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.04em;
        }}
        .dfx-hero h1 {{
            color: #102a43;
            font-size: clamp(2.5rem, 4vw, 3.25rem);
            line-height: 1.05;
            margin: 0;
        }}
        .dfx-kicker {{
            color: #168fa3;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            margin-bottom: 0.35rem;
        }}
        .dfx-subtitle {{
            color: #263f59;
            font-size: clamp(1.1rem, 1.8vw, 1.35rem);
            font-weight: 650;
            margin: 0.3rem 0 0;
        }}
        .dfx-badges {{
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.6rem;
        }}
        .dfx-badge {{
            border: 1px solid #cde1e7;
            border-radius: 999px;
            color: #29536a;
            background: #f4fafb;
            font-size: 0.76rem;
            font-weight: 650;
            padding: 0.32rem 0.72rem;
        }}
        .dfx-section-title {{
            color: #102a43;
            font-size: 1.28rem;
            font-weight: 750;
            margin: 0.15rem 0 0.8rem;
        }}
        .dfx-section-index {{
            color: #168fa3;
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            margin-right: 0.6rem;
        }}
        .dfx-upload-note {{
            background: #f8fbfd;
            border: 1px dashed #b9ceda;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin: 0.25rem 0 0.8rem;
            color: #52677d;
            font-size: 0.88rem;
        }}
        .dfx-metric {{
            background: #f8fafc;
            border: 1px solid #e1e8f0;
            border-radius: 11px;
            padding: 0.72rem 0.8rem;
            min-height: 112px;
            margin-bottom: 0.65rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .dfx-metric-label {{
            color: #52677d;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }}
        .dfx-metric-value {{
            font-size: 1.25rem;
            font-weight: 750;
            color: #102a43;
            line-height: 1.15;
            margin: 0.34rem 0 0.22rem;
            overflow-wrap: anywhere;
        }}
        .dfx-metric-detail {{
            color: #60758a;
            font-size: 0.78rem;
            line-height: 1.25;
        }}
        .dfx-system {{
            background: #ffffff;
            border: 1px solid #d8e3ec;
            border-radius: 12px;
            padding: 0.85rem;
            margin: 0.5rem 0 0.8rem;
        }}
        .dfx-system-title {{
            color: #102a43;
            font-weight: 750;
            margin-bottom: 0.55rem;
        }}
        .dfx-system-row {{
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            border-top: 1px solid #edf2f6;
            padding: 0.38rem 0;
            color: #52677d;
            font-size: 0.82rem;
        }}
        .dfx-system-row strong {{ color: #17354f; }}
        .dfx-footer {{
            background: #ffffff;
            border: 1px solid #dfe7ef;
            border-radius: 13px;
            padding: 0.9rem 1rem;
            margin-top: 1.5rem;
            color: #52677d;
            font-size: 0.86rem;
        }}
        .dfx-footer strong {{ color: #17354f; }}
        .sf-signature {{
            position: absolute;
            right: 26px;
            bottom: 18px;
            z-index: 2;
            display: inline-flex;
            align-items: center;
            gap: 0.52rem;
            color: #102a43;
            opacity: {signature_opacity};
            font-family: "Aptos", "Segoe UI", sans-serif;
            font-size: 0.86rem;
            font-weight: 400;
            letter-spacing: 0.015em;
            pointer-events: none;
            user-select: none;
            filter: drop-shadow(0 2px 4px rgba(16, 42, 67, 0.12));
        }}
        .sf-signature-badge {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.55rem;
            height: 1.55rem;
            border: 1px solid currentColor;
            border-radius: 50%;
            font-size: 0.68rem;
            line-height: 1;
        }}
        .sf-sidebar-credit {{
            color: #60758a;
            font-family: "Aptos", "Segoe UI", sans-serif;
            font-size: 0.74rem;
            line-height: 1.4;
            margin-top: 1rem;
            opacity: 0.72;
        }}
        .sf-sidebar-credit span {{
            color: #29465f;
            font-size: 0.82rem;
        }}
        @media (max-width: 900px) {{
            .dfx-hero {{ padding: 0.8rem; }}
            .dfx-hero h1 {{ font-size: 2.35rem; }}
            .dfx-metric {{ min-height: 102px; }}
            .sf-signature {{
                position: static;
                justify-content: flex-end;
                margin-top: 0.65rem;
                padding-right: 0.15rem;
                font-size: 0.78rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_inference_service() -> MultiModelInferenceService:
    """Load the detector and five selected models once per Streamlit process."""
    return MultiModelInferenceService(CONFIG_PATH)


def display_copy(image: Image.Image) -> Image.Image:
    """Return a bounded preview while leaving the full-resolution image unchanged."""
    preview = image.copy()
    preview.thumbnail(DISPLAY_MAX_SIZE, Image.Resampling.LANCZOS)
    return preview


def read_image(uploaded_file) -> Image.Image | None:
    """Decode a user image with a short UI error and detailed internal logging."""
    if uploaded_file is None:
        return None
    try:
        image = Image.open(uploaded_file)
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        LOGGER.exception("Uploaded image could not be decoded")
        st.error("This image could not be opened. Please choose a valid JPG or PNG file.")
        return None


def confidence_detail(confidence: float, uncertain: bool) -> str:
    """Format classification confidence without enlarging the primary label."""
    return f"{confidence:.1%} confidence" + (" · low confidence" if uncertain else "")


def clean_gender_label(label: str, confidence: float, uncertain: bool) -> tuple[str, str]:
    """Shorten the visible UTKFace label without altering the technical label."""
    if uncertain:
        leaning = "Male · dataset label 0" if label.startswith("Male") else (
            "Female · dataset label 1" if label.startswith("Female") else label
        )
        return "Uncertain", f"Model leaned {leaning} · {confidence:.1%} confidence"
    if label.startswith("Male"):
        return "Male", f"Dataset label 0 · {confidence_detail(confidence, uncertain)}"
    if label.startswith("Female"):
        return "Female", f"Dataset label 1 · {confidence_detail(confidence, uncertain)}"
    return label, confidence_detail(confidence, uncertain)


def metric_card(label: str, value: str, detail: str) -> None:
    """Render a screenshot-friendly metric without default arrow styling."""
    st.markdown(
        f"""
        <div class="dfx-metric">
          <div class="dfx-metric-label">{escape(label)}</div>
          <div class="dfx-metric-value">{escape(value)}</div>
          <div class="dfx-metric-detail">{escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(prediction: FacePrediction, debug_enabled: bool = False) -> None:
    """Render one face in a compact, responsive two-row card."""
    st.markdown(
        f"""
        <div class="dfa-face-title">
          <strong>Face {prediction.face_number}</strong><br>
          <span class="dfa-muted">Detection confidence:
          {prediction.detection_confidence:.1%}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    emotion_col, age_col, gender_col = st.columns(3)
    with emotion_col:
        metric_card(
            "Emotion", prediction.emotion.label,
            confidence_detail(prediction.emotion.confidence,
                              prediction.emotion.uncertain),
        )
    with age_col:
        metric_card("Apparent age estimate", f"{prediction.estimated_age:.1f} years",
                    "Model estimate · not verified age")
    visible_gender, gender_detail = clean_gender_label(
        prediction.gender_class.label,
        prediction.gender_class.confidence,
        prediction.gender_class.uncertain,
    )
    with gender_col:
        metric_card("Gender dataset label", visible_gender, gender_detail)
    mask_col, glasses_col = st.columns(2)
    with mask_col:
        metric_card(
            "Mask status", prediction.mask.label,
            confidence_detail(prediction.mask.confidence, prediction.mask.uncertain),
        )
    with glasses_col:
        metric_card(
            "Eyeglasses status", prediction.glasses.label,
            confidence_detail(prediction.glasses.confidence,
                              prediction.glasses.uncertain),
        )
    with st.expander("View class probabilities"):
        st.json(
            {
                "emotion": prediction.emotion.probabilities,
                "gender_dataset_label": prediction.gender_class.probabilities,
                "mask": prediction.mask.probabilities,
                "eyeglasses": prediction.glasses.probabilities,
                "technical_gender_label": prediction.gender_class.label,
            },
            expanded=False,
        )
    if debug_enabled:
        with st.expander("Developer inference debug"):
            st.json(
                {
                    "emotion": prediction.emotion.debug,
                    "gender_dataset_label": prediction.gender_class.debug,
                    "mask": prediction.mask.debug,
                    "eyeglasses": prediction.glasses.debug,
                },
                expanded=False,
            )


def run_analysis(image: Image.Image, source_name: str) -> None:
    """Run unchanged full-resolution inference and persist the UI result."""
    try:
        with st.spinner("Running facial analysis..."):
            service = load_inference_service()
            predictions = service.analyze(image)
            annotated = annotate_image(image, predictions) if predictions else None
    except FileNotFoundError:
        LOGGER.exception("A selected inference checkpoint is missing")
        st.error(
            "A required model checkpoint is missing. Verify the checkpoint paths "
            "in configs/inference.yaml."
        )
        return
    except (ValueError, RuntimeError, ImportError):
        LOGGER.exception("Facial inference failed")
        st.error(
            "Analysis could not be completed. Check the local model files and "
            "application log, then try again."
        )
        return
    except Exception:  # Streamlit should never expose a presentation traceback.
        LOGGER.exception("Unexpected Streamlit inference failure")
        st.error("An unexpected inference error occurred. Please try another image.")
        return
    if not predictions:
        st.session_state.pop("analysis_result", None)
        st.warning(
            "No face was detected. Try a clearer, front-facing image with better lighting."
        )
        return
    st.session_state.analysis_result = {
        "source_name": source_name,
        "annotated": annotated,
        "predictions": predictions,
    }
    face_word = "face" if len(predictions) == 1 else "faces"
    st.success(f"Analysis complete — {len(predictions)} {face_word} detected.")


def render_results(debug_enabled: bool = False) -> None:
    """Show bounded annotation and compact cards in a two-column result layout."""
    result = st.session_state.get("analysis_result")
    if not result:
        return
    st.markdown(
        '<div class="dfx-section-title"><span class="dfx-section-index">02</span>'
        "Analysis Results</div>",
        unsafe_allow_html=True,
    )
    image_col, results_col = st.columns([1, 1.15], gap="large")
    annotated: Image.Image = result["annotated"]
    with image_col:
        st.image(
            display_copy(annotated),
            caption=f"Annotated {result['source_name']}",
        )
        full_resolution_buffer = BytesIO()
        annotated.save(full_resolution_buffer, format="PNG")
        st.download_button(
            "Download full-resolution annotated image",
            full_resolution_buffer.getvalue(),
            file_name="deepfacex_annotated.png",
            mime="image/png",
            use_container_width=True,
        )
    with results_col:
        for prediction in result["predictions"]:
            with st.container(border=True):
                render_prediction_card(prediction, debug_enabled)


def render_information() -> None:
    """Preserve model, limitation, ethics, and privacy information."""
    with st.expander("Models, limitations and responsible use"):
        st.markdown("#### Validation-selected models")
        st.table(
            {
                "Task": ["Emotion", "Age", "Gender source label", "Mask", "Eyeglasses"],
                "Model": ["ResNet-18", "ResNet-18", "ResNet-18",
                          "ResNet-18", "Eye-focused CNN"],
                "Dataset": ["FER2013", "UTKFace", "UTKFace",
                            "Face Mask Dataset", "CelebA"],
                "Held-out result": [
                    "Accuracy .4800 · Macro-F1 .4050",
                    "MAE 7.981 · RMSE 11.077 · R² .6890",
                    "Accuracy .8691 · F1 .8641 · AUC .9471",
                    "Accuracy .9788 · F1 .9786 · AUC .9972",
                    "τ .685 · Accuracy .9558 · F1 .6533 · PR-AUC .7138",
                ],
            }
        )
        st.caption(
            "Metrics use separate datasets and test partitions and are not "
            "directly comparable."
        )
        st.markdown(
            """
**Responsible interpretation**

- Age is an estimate; visible expression is not a reliable reading of mental state.
- UTKFace supplies binary source labels, not verified gender identity.
- Dataset bias, pose, lighting, resolution and occlusion affect all outputs.
- The system performs no identity recognition.
- Do not use it for medical, hiring, education, insurance, policing,
  surveillance or other high-stakes decisions.

**Privacy:** Images are processed in memory and are not intentionally retained
unless the user downloads the annotated result.
"""
        )


def sidebar() -> bool:
    """Render concise status plus optional technical settings."""
    inference_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    with st.sidebar:
        st.markdown("## DeepFaceX")
        presentation_mode = st.checkbox("Presentation mode", value=True)
        st.markdown(
            f"""
<div class="dfx-system">
  <div class="dfx-system-title">System Status</div>
  <div class="dfx-system-row"><span>Face detector</span><strong>MTCNN</strong></div>
  <div class="dfx-system-row"><span>Task models</span><strong>5 loaded</strong></div>
  <div class="dfx-system-row"><span>Device</span><strong>
  {"CUDA" if torch.cuda.is_available() else "CPU"}</strong></div>
  <div class="dfx-system-row"><span>Glasses threshold</span><strong>
  {inference_config["tasks"]["glasses"]["positive_threshold"]:.3f}</strong></div>
</div>
""",
            unsafe_allow_html=True,
        )
        if not presentation_mode:
            with st.expander("Inference settings"):
                detector = inference_config["face_detector"]
                st.write(f"Minimum detector confidence: "
                         f"{detector['minimum_confidence']:.0%}")
                st.write(f"Minimum face size: {detector['minimum_face_size']} px")
                st.write(
                    "Low-confidence warning: below "
                    f"{inference_config['confidence_warning_threshold']:.0%}"
                )
                st.write(f"Aligned crop: {detector['aligned_crop_size']} px")
                st.write("Task inputs: 96 px, except glasses at 64 px")
        st.caption("For educational and research demonstration only.")
        st.markdown(
            """
            <div class="sf-sidebar-credit">
              Created by<br><span>Shah Faisal</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return presentation_mode


presentation_mode = sidebar()
apply_styles(presentation_mode)

st.markdown(
    """
    <div class="dfx-hero">
      <div class="dfx-kicker">MULTI-MODEL FACIAL ANALYSIS</div>
      <div class="dfx-brand-row">
        <span class="dfx-mark">DFX</span>
        <h1>DeepFaceX</h1>
      </div>
      <div class="dfx-subtitle">Multi-Task Facial Intelligence</div>
      <div class="dfx-badges">
        <span class="dfx-badge">Emotion</span>
        <span class="dfx-badge">Age</span>
        <span class="dfx-badge">Gender</span>
        <span class="dfx-badge">Mask</span>
        <span class="dfx-badge">Eyeglasses</span>
      </div>
      <div class="sf-signature" aria-label="Created by Shah Faisal">
        <span class="sf-signature-badge">R</span>
        <span>Shah Faisal</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

controls_col, preview_col = st.columns([0.9, 1.1], gap="large")
selected_image: Image.Image | None = None
source_name = "image"

with controls_col:
    st.markdown(
        '<div class="dfx-section-title"><span class="dfx-section-index">01</span>'
        "Analyze an Image</div>",
        unsafe_allow_html=True,
    )
    input_method = st.radio(
        "Input source",
        ["Upload image", "Camera capture"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )
    if input_method == "Camera capture":
        captured = st.camera_input("Capture a still image")
        selected_image = read_image(captured)
        source_name = "camera capture"
        st.caption("Camera input analyzes one still frame; continuous video is not used.")
    else:
        st.markdown(
            """
            <div class="dfx-upload-note">
              <strong>Upload a JPG or PNG image</strong><br>
              Clear, front-facing images with good lighting produce the best
              results. Multiple faces are supported.
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            help="The full-resolution file is used for inference; only the preview is resized.",
        )
        selected_image = read_image(uploaded)
        if uploaded is not None:
            source_name = uploaded.name

    analyze = st.button(
        "Analyze Faces",
        type="primary",
        disabled=selected_image is None,
        use_container_width=True,
    )
    if selected_image is None:
        st.caption("Supported formats: JPG, JPEG and PNG.")

with preview_col:
    st.markdown(
        '<div class="dfx-section-title"><span class="dfx-section-index">'
        "PREVIEW</span>Image Preview</div>",
        unsafe_allow_html=True,
    )
    if selected_image is None:
        st.markdown(
            """
            <div class="dfa-empty">
              <strong>Upload a JPG or PNG image to begin.</strong>
              Use a clear, front-facing image.<br>
              Multiple faces are supported.<br>
              Good lighting improves face detection.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.image(display_copy(selected_image), caption="Uploaded image")
        st.markdown(
            """
            <div class="dfa-card">
              <strong>Ready for analysis</strong><br>
              <span class="dfa-muted">
              The original full-resolution image will be used by the detector.
              The preview is resized only for the page layout.
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

if analyze and selected_image is not None:
    run_analysis(selected_image, source_name)

render_results(debug_enabled=not presentation_mode)
if not presentation_mode:
    render_information()
else:
    with st.expander("About the models and responsible use"):
        st.write(
            "Five validation-selected task models run after MTCNN face "
            "detection. Predictions are estimates and must not be used for "
            "high-stakes decisions."
        )

st.markdown(
    """
    <div class="dfx-footer">
      <strong>Responsible Use</strong><br>
      This application is an educational demonstration. Predictions are
      estimates and may be affected by lighting, pose, image quality, dataset
      bias and domain shift. It must not be used for high-stakes decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
