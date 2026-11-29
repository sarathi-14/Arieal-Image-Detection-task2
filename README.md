# Aerial Object Classification & Detection

**AI-Powered Bird and Drone Classification & Detection System** using Deep Learning, Transfer Learning, Computer Vision, Ultralytics YOLOv8, and Streamlit.

---

## 1. Project Overview

Aerial Object Classification & Detection is an end-to-end computer vision system designed to distinguish between **Birds** and **Drones** in aerial imagery. It provides a modular training and evaluation pipeline (Custom CNN + Transfer Learning), an optional YOLOv8 object detection module, Jupyter notebooks for analysis and experimentation, automated unit tests, and an interactive dark-themed Streamlit web dashboard (**Aerial Object Intelligence System**).

## 2. Problem Statement

Automated aerial monitoring and airspace awareness require distinguishing small airborne objects such as birds and unmanned aerial vehicles (drones) across varying sky conditions, lighting, scales, and backgrounds. Misclassifying birds as drones (or vice versa) causes false alerts or missed detections.

## 3. Objectives

- Build a clean, reproducible preprocessing and augmentation pipeline for aerial RGB images.
- Implement a CPU-friendly **Custom CNN** baseline for binary classification (`Bird` vs. `Drone`).
- Implement **Transfer Learning** using `MobileNetV2`, `EfficientNetB0`, and `ResNet50` with architecture-specific preprocessing and optional fine-tuning.
- Evaluate all trained models on an untouched test split using Accuracy, Precision, Recall, F1-score, Confusion Matrices, and training curves.
- Implement an optional **YOLOv8** object detection module for bounding-box localization.
- Deliver a responsive **Streamlit** web application with cached inference and graceful handling of missing models.

## 4. Features

- **Modular Python Package (`src/`)**: Decoupled configuration, dataset scanning, preprocessing, augmentation, model builders, training, evaluation, and inference.
- **6 Jupyter Notebooks (`notebooks/`)**: Step-by-step analysis, preprocessing verification, Custom CNN training, Transfer Learning, evaluation, and YOLOv8 training.
- **Optional YOLOv8 Module (`detection/`)**: Dataset annotation validator, `data.yaml` resolver, CPU/GPU training script, and inference helper.
- **Interactive Streamlit UI (`app/app.py`)**: Dark navy/cyan dashboard with Home, Image Classification, Object Detection, Model Performance, and About sections.
- **Automated Tests (`tests/`)**: Pytest suite validating image loading, preprocessing, class mappings, model building, prediction math, and missing-model handling.

## 5. Technologies Used

- **Language:** Python 3.13
- **Deep Learning:** TensorFlow / Keras
- **Object Detection:** Ultralytics YOLOv8
- **Computer Vision:** OpenCV, Pillow
- **Data & Evaluation:** NumPy, Pandas, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Framework:** Streamlit
- **Testing & Notebooks:** Pytest, JupyterLab

## 6. Dataset Description & Directory Structure

Place the two datasets inside `data/` (or at the project root) without modifying original files:

```text
data/
├── classification_dataset/
│   ├── train/
│   │   ├── bird/
│   │   └── drone/
│   ├── valid/          # or validation/
│   │   ├── bird/
│   │   └── drone/
│   └── test/
│       ├── bird/
│       └── drone/
└── object_detection_Dataset/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

- **Classification Expected Total:** 3,319 RGB JPG images (`Bird`: 1,414 train / 217 valid / 121 test; `Drone`: 1,248 train / 225 valid / 94 test).
- **Detection Expected Total:** 3,319 images with YOLO-format `.txt` labels (`class_id x_center y_center width height`).

## 7. System Architecture

```text
Aerial_Object_Classification_Detection/
├── app/
│   ├── app.py                  # Streamlit UI ("Aerial Object Intelligence System")
│   └── utils.py                # Cached model loading & image decoding helpers
├── detection/
│   ├── __init__.py
│   ├── data.yaml               # YOLOv8 dataset configuration template
│   ├── detect.py               # YOLOv8 inference & bounding-box rendering
│   └── train_yolo.py           # YOLO dataset validator & YOLOv8n training
├── models/
│   ├── classification/         # Saved .keras models
│   └── detection/              # Saved YOLOv8 .pt weights
├── notebooks/
│   ├── 01_Dataset_Analysis.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Custom_CNN_Training.ipynb
│   ├── 04_Transfer_Learning.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   └── 06_YOLOv8_Training.ipynb
├── outputs/
│   ├── charts/
│   ├── confusion_matrices/
│   ├── evaluation_reports/
│   └── predictions/
├── src/
│   ├── __init__.py
│   ├── augmentation.py         # Training-only Keras augmentation pipeline
│   ├── config.py               # Paths, hyperparameters, class mappings, runtime setup
│   ├── data_loader.py          # Dataset scanner & tf.data.Dataset builder
│   ├── evaluate.py             # Test-set metrics, confusion matrices & comparison charts
│   ├── model_builder.py        # Custom CNN & Transfer Learning architectures
│   ├── predict.py              # Reusable inference & probability mapping
│   ├── preprocessing.py        # RGB loading, 224x224 resizing & model-specific scaling
│   ├── train_cnn.py            # Custom CNN training script
│   └── train_transfer_learning.py
├── tests/
│   ├── test_prediction.py
│   └── test_preprocessing.py
├── .streamlit/config.toml
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. Preprocessing & Augmentation Methodology

- **Consistent Class Mapping:** `bird -> 0`, `drone -> 1` across train, validation, and test splits.
- **Image Loading & Resizing:** Safe RGB conversion and bilinear resizing to `224 × 224 × 3`.
- **Architecture-Specific Scaling:**
  - `custom_cnn`: normalized to `[0, 1]`
  - `mobilenetv2`: scaled to `[-1, 1]` via `mobilenet_v2.preprocess_input`
  - `efficientnetb0`: `[0, 255]` float32 via `efficientnet.preprocess_input`
  - `resnet50`: Caffe-style BGR & ImageNet mean subtraction via `resnet50.preprocess_input`
- **Training-Only Augmentation:** Horizontal flip, small rotation, zoom, brightness, and contrast adjustments. Validation and test splits are never augmented.

## 9. Model Architectures

- **Custom CNN:** 4 Conv2D blocks (32, 64, 128, 256 filters) with ReLU, BatchNormalization (blocks 1–3), MaxPooling2D, GlobalAveragePooling2D, Dense(128, ReLU), Dropout(0.5), and Sigmoid output. Trained with Adam and Binary Cross-Entropy using `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
- **Transfer Learning:** `MobileNetV2` (lightweight baseline), `EfficientNetB0`, and `ResNet50` initialized with ImageNet weights, frozen base head training followed by low-LR (`1e-5`) fine-tuning of upper layers.

## 10. Model Evaluation & Results

Evaluated on the untouched test split (`215` images: `121` Bird, `94` Drone):

| Model | Accuracy | Precision | Recall | F1-score | Training Time (s) | Inference (ms/img) | Model Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | **0.9907** | **1.0000** | **0.9787** | **0.9892** | 365.26 | 26.58 | 11.07 |
| **EfficientNetB0** | **0.9860** | **0.9892** | **0.9787** | **0.9840** | 468.63 | 39.06 | 18.15 |
| **Custom CNN** | **0.8186** | **0.8481** | **0.7128** | **0.7746** | 1473.98 | 13.26 | 4.90 |

*Note: `ResNet50` was omitted on CPU in favor of lightweight `MobileNetV2` and `EfficientNetB0`.*

All evaluation charts, confusion matrices, and CSV/JSON reports are saved under `outputs/` and rendered live in the Streamlit **Model Performance** dashboard.

## 11. Optional YOLOv8 Implementation

Trained `yolov8n.pt` on `object_detection_Dataset` (`2,728` train / `448` valid / `224` test images, `imgsz=416`, `epochs=3`, CPU).

Test-set evaluation (`224` images, `273` instances):
- **Precision:** `0.737`
- **Recall:** `0.674`
- **mAP@50:** `0.711` (`Bird`: `0.604`, `Drone`: `0.818`)
- **mAP@50-95:** `0.422`

Run dataset validation and training with:

```bash
python -m detection.train_yolo --epochs 15 --batch 8
```

Best weights are saved to `models/detection/yolov8n_best.pt`.

## 12. Installation & Execution Instructions

### Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Train & Evaluate Models

```bash
# 1. Train Custom CNN
python -m src.train_cnn --epochs 20 --batch-size 16

# 2. Train Transfer Learning Models (MobileNetV2, EfficientNetB0, ResNet50)
python -m src.train_transfer_learning --models mobilenetv2 efficientnetb0 resnet50

# 3. Evaluate on Untouched Test Set
python -m src.evaluate

# 4. (Optional) Train YOLOv8n Detector
python -m detection.train_yolo --epochs 15 --batch 8
```

### Run Automated Tests

```bash
pytest -v
```

### Launch Streamlit Web Application

```bash
streamlit run app/app.py
```

## 13. Project Limitations & Future Enhancements

- **Limitations:** Experimental prototype; accuracy depends on dataset quality and degrades under severe motion blur, night imagery, or heavy occlusion. Not certified for aviation safety or security operations.
- **Future Enhancements:** Real-time RTSP/webcam stream inference, Grad-CAM visual explainability, ONNX/TFLite edge quantization, and expanded multi-class aerial taxonomy.

## 14. GitHub Setup & Push Commands

Ensure datasets (`data/`), virtual environments (`.venv/`), and large weights (`*.keras`, `*.pt`) remain excluded via `.gitignore`:

```bash
git init
git add .
git commit -m "Initial commit: Aerial Object Classification & Detection project"
git branch -M main
git remote add origin https://github.com/<your-username>/Aerial-Object-Classification-Detection.git
git push -u origin main
```
