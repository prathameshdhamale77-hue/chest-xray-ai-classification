
import json
import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image
from tensorflow import keras

from src.config import ARTIFACT_DIR, IMAGE_SIZE


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Chest X-Ray AI Studio",
    page_icon="X",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# THEME
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #111619;
        color: #E8EEEE;
    }

    [data-testid="stSidebar"] {
        background: #171F23;
        border-right: 1px solid #293438;
    }

    [data-testid="stSidebar"] * {
        color: #DCE5E5;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        color: #F0F4F3 !important;
        letter-spacing: -0.5px;
    }

    p, label, .stMarkdown {
        color: #C2CDCD;
    }

    .eyebrow {
        color: #83B9AC;
        text-transform: uppercase;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1.8px;
        margin-bottom: 8px;
    }

    .subtitle {
        color: #93A3A4;
        font-size: 0.95rem;
        margin-bottom: 24px;
    }

    .panel {
        background: #192226;
        border: 1px solid #2C393D;
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 16px;
    }

    .panel-label {
        color: #94A5A5;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }

    .panel-value {
        color: #F0F5F3;
        font-size: 1.8rem;
        font-weight: 700;
    }

    .panel-note {
        color: #8EA09F;
        font-size: 0.82rem;
        margin-top: 5px;
    }

    .status {
        border-radius: 8px;
        padding: 16px 18px;
        font-weight: 600;
        margin: 14px 0;
    }

    .status-normal {
        background: #1B3029;
        border: 1px solid #356B55;
        color: #A8D9BD;
    }

    .status-pneumonia {
        background: #352A25;
        border: 1px solid #8B5A42;
        color: #E7B79C;
    }

    .disclaimer {
        background: #292B26;
        border: 1px solid #665D3C;
        color: #D6C99B;
        border-radius: 9px;
        padding: 15px;
        font-size: 0.85rem;
        margin: 18px 0;
    }

    .stButton > button {
        background: #83B9AC;
        color: #10201D;
        border: none;
        border-radius: 7px;
        font-weight: 700;
        min-height: 44px;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #A0CCBF;
        color: #10201D;
        border: none;
    }

    [data-testid="stFileUploader"] {
        background: #192226;
        border: 1px dashed #526467;
        border-radius: 10px;
        padding: 15px;
    }

    [data-testid="stMetric"] {
        background: #192226;
        border: 1px solid #2C393D;
        padding: 18px;
        border-radius: 10px;
    }

    [data-testid="stMetricLabel"] {
        color: #9EAEAE;
    }

    [data-testid="stMetricValue"] {
        color: #EAF2EF;
    }

    hr {
        border-color: #2C393D;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

MODEL_PATH = ARTIFACT_DIR / "best_model.keras"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
HISTORY_PATH = ARTIFACT_DIR / "history.json"
CONFUSION_PATH = ARTIFACT_DIR / "confusion_matrix.png"
MISCLASSIFIED_PATH = ARTIFACT_DIR / "misclassified.png"


# --------------------------------------------------
# MODEL AND DATA LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as file:
            return json.load(file)
    return {}


@st.cache_data
def load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r") as file:
            return json.load(file)
    return {}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def metric_value(value, suffix=""):
    if value is None:
        return "N/A"

    return f"{float(value) * 100:.2f}{suffix}"


def show_header(title, description):
    st.markdown('<div class="eyebrow">CHEST X-RAY AI STUDIO</div>',
                unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


def show_disclaimer():
    st.markdown("""
    <div class="disclaimer">
        <strong>Educational prototype only</strong><br>
        This model is not clinically validated. Its output is not a
        diagnosis or medical probability and must not guide treatment
        decisions. Medical images should be assessed by qualified
        healthcare professionals.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## X-Ray AI Studio")
    st.caption("Deep Learning Research Project")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Image Analysis",
            "Model Performance"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**MODEL INFORMATION**")
    st.caption("Architecture: CNN")
    st.caption("Framework: TensorFlow")
    st.caption("Input: Chest X-ray")
    st.caption("Classes: Normal / Pneumonia")

    st.divider()
    st.caption("Version 1.0 · Educational Prototype")


# --------------------------------------------------
# CHECK MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error("Trained model not found. Please train the CNN first.")
    st.stop()

metrics = load_metrics()


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    show_header(
        "Project Overview",
        "A deep learning prototype for chest X-ray image classification."
    )

    show_disclaimer()

    st.markdown("### Model evaluation")

    accuracy = metrics.get("accuracy")
    precision = metrics.get("precision_pneumonia")
    recall = metrics.get("recall_pneumonia")
    f1 = metrics.get("f1_pneumonia")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Accuracy", metric_value(accuracy, "%"))

    with c2:
        st.metric("Precision", metric_value(precision, "%"))

    with c3:
        st.metric("Recall", metric_value(recall, "%"))

    with c4:
        st.metric("F1 Score", metric_value(f1, "%"))

    st.caption("Metrics are from the saved evaluation results, not live predictions.")

    st.divider()

    left, right = st.columns([1.2, 0.8])

    with left:
        st.markdown("### Project architecture")

        st.markdown("""
        <div class="panel">
            <div class="panel-label">Processing pipeline</div>
            <p>01 &nbsp; Image preprocessing</p>
            <p>02 &nbsp; Image resizing and normalization</p>
            <p>03 &nbsp; Convolutional Neural Network</p>
            <p>04 &nbsp; Binary classification</p>
            <p>05 &nbsp; Evaluation and visualization</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("### Classification classes")

        st.markdown("""
        <div class="panel">
            <div class="panel-label">Class 01</div>
            <div class="panel-value">NORMAL</div>
            <div class="panel-note">First model output class</div>
            <hr>
            <div class="panel-label">Class 02</div>
            <div class="panel-value">PNEUMONIA</div>
            <div class="panel-note">Second model output class</div>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Navigate to Image Analysis to test an image, or "
        "Model Performance to inspect evaluation visualizations."
    )


# ==================================================
# PAGE 2: IMAGE ANALYSIS
# ==================================================

elif page == "Image Analysis":

    show_header(
        "Image Analysis",
        "Upload a chest X-ray and inspect the CNN model output."
    )

    show_disclaimer()

    uploaded_file = st.file_uploader(
        "Upload an X-ray image",
        type=["jpg", "jpeg", "png"],
        key="xray_upload"
    )

    if uploaded_file:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.divider()

            preview_col, result_col = st.columns([1.1, 0.9], gap="large")

            with preview_col:
                st.markdown("### Image preview")

                st.image(
                    image,
                    caption="Uploaded chest X-ray",
                    use_container_width=True
                )

                st.caption(
                    f"Image dimensions: {image.width} × {image.height}"
                )

            with result_col:
                st.markdown("### Model analysis")

                st.markdown("""
                <div class="panel">
                    <div class="panel-label">Analysis status</div>
                    <div class="panel-value">Ready</div>
                    <div class="panel-note">CNN model loaded from saved artifacts</div>
                </div>
                """, unsafe_allow_html=True)

                if st.button(
                    "Run image analysis",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner("Processing image..."):

                        resized = image.resize(IMAGE_SIZE)

                        image_array = np.asarray(
                            resized,
                            dtype=np.float32
                        )

                        image_array = np.expand_dims(
                            image_array,
                            axis=0
                        )

                        model = load_model()

                        prediction = float(
                            model.predict(
                                image_array,
                                verbose=0
                            ).reshape(-1)[0]
                        )

                        normal_score = 1.0 - prediction

                        st.session_state["prediction"] = prediction
                        st.session_state["normal_score"] = normal_score

            if "prediction" in st.session_state:

                prediction = st.session_state["prediction"]
                normal_score = st.session_state["normal_score"]

                st.divider()
                st.markdown("### Classification output")

                score_col1, score_col2 = st.columns(2)

                with score_col1:
                    st.metric(
                        "NORMAL model score",
                        f"{normal_score * 100:.2f}%"
                    )

                with score_col2:
                    st.metric(
                        "PNEUMONIA model score",
                        f"{prediction * 100:.2f}%"
                    )

                if prediction >= 0.5:
                    st.markdown("""
                    <div class="status status-pneumonia">
                        Model output class: PNEUMONIA
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="status status-normal">
                        Model output class: NORMAL
                    </div>
                    """, unsafe_allow_html=True)

                st.caption(
                    "The displayed scores are outputs of the model. "
                    "They are not calibrated medical probabilities."
                )

        except Exception as error:
            st.error(f"Unable to process this image: {error}")

    else:
        st.markdown("""
        <div class="panel">
            <div class="panel-label">Image input</div>
            <div class="panel-value">No image selected</div>
            <div class="panel-note">
                Upload a JPG, JPEG, or PNG image to begin.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    show_header(
        "Model Performance",
        "Evaluation results and training visualizations."
    )

    st.markdown("### Test evaluation metrics")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Accuracy", metric_value(metrics.get("accuracy"), "%"))

    with c2:
        st.metric(
            "Precision",
            metric_value(metrics.get("precision_pneumonia"), "%")
        )

    with c3:
        st.metric(
            "Recall",
            metric_value(metrics.get("recall_pneumonia"), "%")
        )

    with c4:
        st.metric(
            "F1 Score",
            metric_value(metrics.get("f1_pneumonia"), "%")
        )

    st.divider()

    st.markdown("### Confusion matrix")

    if CONFUSION_PATH.exists():
        st.image(
            str(CONFUSION_PATH),
            caption="Model confusion matrix",
            use_container_width=True
        )
    else:
        st.info("Confusion matrix image was not found in artifacts.")

    st.divider()

    st.markdown("### Training history")

    history = load_history()

    if history:

        available_metrics = [
            key for key in history.keys()
            if isinstance(history[key], list)
            and len(history[key]) > 0
        ]

        if available_metrics:

            selected_metrics = [
                key for key in available_metrics
                if key in [
                    "accuracy",
                    "val_accuracy",
                    "loss",
                    "val_loss",
                    "auc",
                    "val_auc"
                ]
            ]

            if selected_metrics:

                history_df = pd.DataFrame({
                    key: history[key]
                    for key in selected_metrics
                })

                st.line_chart(history_df, use_container_width=True)

            else:
                st.info("No standard training metrics were found.")

        else:
            st.info("Training history format could not be interpreted.")

    else:
        st.info("Training history file was not found.")

    st.divider()

    st.markdown("### Misclassified examples")

    if MISCLASSIFIED_PATH.exists():
        st.image(
            str(MISCLASSIFIED_PATH),
            caption="Examples of images misclassified by the model",
            use_container_width=True
        )
    else:
        st.info("Misclassified image visualization was not found.")

    st.caption(
        "Evaluation results are specific to this dataset and experimental "
        "setup. They do not represent clinical performance."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Chest X-Ray AI Studio | Python · TensorFlow · CNN · Streamlit"
)

