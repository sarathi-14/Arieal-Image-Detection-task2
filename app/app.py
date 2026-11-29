"""Aerial Object Intelligence System — Streamlit Web Application."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.utils import (
    decode_uploaded_image,
    list_classifier_options,
    load_evaluation_artifacts,
    pil_to_png_bytes,
    run_cached_classification,
    run_cached_detection,
    yolo_ready,
)

st.set_page_config(
    page_title="Aerial Object Intelligence System",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #1E3A5F;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
    }
    .main-title {
        color: #38BDF8;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .main-subtitle {
        color: #CBD5E1;
        font-size: 1.05rem;
        margin: 0;
    }
    .info-card {
        background-color: #131D31;
        border: 1px solid #1E3A5F;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .pred-badge-bird {
        background-color: #0C4A6E;
        border: 1px solid #38BDF8;
        color: #E0F2FE;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 1.25rem;
        font-weight: 700;
        text-align: center;
    }
    .pred-badge-drone {
        background-color: #1E293B;
        border: 1px solid #0EA5E9;
        color: #38BDF8;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 1.25rem;
        font-weight: 700;
        text-align: center;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="main-header">
        <div class="main-title">Aerial Object Intelligence System</div>
        <p class="main-subtitle">AI-Powered Bird and Drone Classification &amp; Detection</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "Select Module",
        options=[
            "Home Dashboard",
            "Image Classification",
            "Object Detection",
            "Model Performance",
            "About Project",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    available_models = list_classifier_options()
    st.caption(f"Trained Classifiers: **{len(available_models)}**")
    st.caption(f"YOLOv8 Detector: **{'Ready' if yolo_ready() else 'Not Trained'}**")


def render_home() -> None:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Project Overview</h4>
                <p>
                    This system analyzes aerial imagery using Deep Learning and Computer Vision to
                    distinguish between <strong>Birds</strong> and <strong>Drones</strong>. It combines
                    a Custom Convolutional Neural Network (CNN), Transfer Learning backbones
                    (MobileNetV2, EfficientNetB0, ResNet50), and an optional YOLOv8 object detector.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-card">
                <h4>Key Objectives</h4>
                <ul>
                    <li>Classify uploaded aerial images into Bird vs. Drone with calibrated probabilities.</li>
                    <li>Compare Custom CNN and Transfer Learning architectures on an untouched test split.</li>
                    <li>Provide optional bounding-box localization using Ultralytics YOLOv8.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Technology Stack</h4>
                <ul>
                    <li><strong>Deep Learning:</strong> TensorFlow / Keras</li>
                    <li><strong>Object Detection:</strong> Ultralytics YOLOv8</li>
                    <li><strong>Vision:</strong> OpenCV, Pillow</li>
                    <li><strong>Evaluation:</strong> Scikit-learn, Seaborn</li>
                    <li><strong>Interface:</strong> Streamlit</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("System Status & Available Models")
    c1, c2, c3 = st.columns(3)
    c1.metric("Target Classes", "2 (Bird, Drone)")
    c2.metric("Trained Classifiers", len(available_models))
    c3.metric("YOLOv8 Detection", "Available" if yolo_ready() else "Not Trained")


def render_classification() -> None:
    st.subheader("Aerial Image Classification")

    if not available_models:
        st.warning(
            "No trained classification models were found in `models/classification/`. "
            "Please place your dataset and run `python -m src.train_cnn` or "
            "`python -m src.train_transfer_learning` to train a model first."
        )
        return

    col_left, col_right = st.columns([1, 1])

    with col_left:
        selected_key = st.selectbox(
            "Select Classification Model",
            options=list(available_models.keys()),
            format_func=lambda k: available_models[k],
        )
        uploaded_file = st.file_uploader(
            "Upload an aerial image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            image, err = decode_uploaded_image(uploaded_file)
            if err:
                st.error(err)
                return
            st.image(image, caption="Uploaded Image Preview", use_container_width=True)
            predict_clicked = st.button("Predict", type="primary", use_container_width=True)
        else:
            image = None
            predict_clicked = False

    with col_right:
        if predict_clicked and image is not None:
            try:
                result = run_cached_classification(image, selected_key)
                badge_cls = "pred-badge-bird" if result["predicted_class"] == "bird" else "pred-badge-drone"
                st.markdown(
                    f'<div class="{badge_cls}">{result["display_label"]}</div>',
                    unsafe_allow_html=True,
                )
                st.write("")

                m1, m2 = st.columns(2)
                m1.metric("Confidence", f"{result['confidence_pct']:.2f}%")
                m2.metric("Inference Time", f"{result['inference_time_ms']:.2f} ms")

                st.markdown("#### Class Probability Distribution")
                probs = result["probabilities"]
                st.progress(probs["bird"] / 100.0, text=f"Bird: {probs['bird']:.2f}%")
                st.progress(probs["drone"] / 100.0, text=f"Drone: {probs['drone']:.2f}%")

                prob_df = pd.DataFrame(
                    {"Class": ["Bird", "Drone"], "Probability (%)": [probs["bird"], probs["drone"]]}
                ).set_index("Class")
                st.bar_chart(prob_df)

                st.caption(f"Model: **{result['model_name']}** (`{result['model_key']}`)")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        else:
            st.info("Upload an image and click **Predict** to view classification results.")

    st.divider()
    st.caption(
        "Disclaimer: This is an experimental image-classification system and is not a "
        "certified security, defense, or aviation safety system."
    )


def render_detection() -> None:
    st.subheader("Optional YOLOv8 Object Detection")

    if not yolo_ready():
        st.info(
            "The optional YOLOv8 object detection model has not yet been trained "
            "(missing `models/detection/yolov8n_best.pt`). "
            "Run `python -m detection.train_yolo` after preparing `object_detection_Dataset` to enable detection."
        )
        return

    conf_thresh = st.slider("Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
    uploaded_file = st.file_uploader(
        "Upload an image for object detection (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="yolo_uploader",
    )

    if uploaded_file is not None:
        image, err = decode_uploaded_image(uploaded_file)
        if err:
            st.error(err)
            return

        if st.button("Run Object Detection", type="primary"):
            try:
                det_result = run_cached_detection(image, conf_threshold=conf_thresh)
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.image(det_result["annotated_image"], caption="Annotated Detection Result", use_container_width=True)
                    st.download_button(
                        label="Download Annotated Image",
                        data=pil_to_png_bytes(det_result["annotated_image"]),
                        file_name="aerial_detection_result.png",
                        mime="image/png",
                    )
                with c2:
                    st.metric("Objects Detected", det_result["count"])
                    st.metric("Inference Time", f"{det_result['inference_time_ms']:.2f} ms")
                    if det_result["detections"]:
                        st.dataframe(pd.DataFrame(det_result["detections"]), use_container_width=True)
                    else:
                        st.warning("No objects detected above the selected confidence threshold.")
            except Exception as exc:
                st.error(f"Object detection failed: {exc}")


def render_performance() -> None:
    st.subheader("Model Performance & Evaluation")
    artifacts = load_evaluation_artifacts()

    if artifacts["comparison_df"] is None:
        st.info(
            "No evaluation results found yet in `outputs/evaluation_reports/model_comparison.csv`. "
            "Train at least one model and run `python -m src.evaluate` to populate real test metrics."
        )
        return

    st.markdown("#### Model Comparison Table (Untouched Test Set)")
    st.dataframe(artifacts["comparison_df"], use_container_width=True)

    if artifacts["comparison_chart"] is not None:
        st.markdown("#### Accuracy, Precision, Recall & F1 Comparison")
        st.image(str(artifacts["comparison_chart"]), use_container_width=True)

    if artifacts["confusion_matrices"]:
        st.markdown("#### Confusion Matrices")
        cols = st.columns(min(len(artifacts["confusion_matrices"]), 2))
        for idx, cm_path in enumerate(artifacts["confusion_matrices"]):
            cols[idx % 2].image(str(cm_path), caption=cm_path.stem.replace("_", " ").title(), use_container_width=True)

    if artifacts["history_charts"]:
        st.markdown("#### Training & Validation History")
        cols = st.columns(min(len(artifacts["history_charts"]), 2))
        for idx, hist_path in enumerate(artifacts["history_charts"]):
            cols[idx % 2].image(str(hist_path), caption=hist_path.stem.replace("_", " ").title(), use_container_width=True)


def render_about() -> None:
    st.subheader("About the Project")
    st.markdown(
        """
        **Problem Statement:** Distinguishing small aerial objects such as birds and unmanned aerial
        vehicles (drones) in diverse sky, lighting, and background conditions is challenging for
        automated visual monitoring systems.

        **Methodology:**
        1. **Dataset Validation:** Inspect split balance, image readability, dimensions, and YOLO bounding boxes.
        2. **Preprocessing & Augmentation:** Resize to 224×224 RGB, apply architecture-specific scaling, and augment training images only.
        3. **Modeling:** Train a 4-block Custom CNN baseline alongside Transfer Learning models (`MobileNetV2`, `EfficientNetB0`, `ResNet50`).
        4. **Evaluation:** Measure Accuracy, Precision, Recall, F1-score, and Confusion Matrices on an untouched test split.
        5. **Optional Detection:** Localize multiple objects with Ultralytics YOLOv8.

        **Real-World Applications:** Wildlife monitoring, airport perimeter awareness, and research prototyping.

        **Limitations:** Experimental academic/internship prototype trained on finite aerial datasets;
        performance can degrade under extreme motion blur, night/low-light scenes, or heavy occlusion.
        """
    )


if page == "Home Dashboard":
    render_home()
elif page == "Image Classification":
    render_classification()
elif page == "Object Detection":
    render_detection()
elif page == "Model Performance":
    render_performance()
elif page == "About Project":
    render_about()
