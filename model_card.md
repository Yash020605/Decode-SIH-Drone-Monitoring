# YOLO11n Model Card: Pothole Detection

## Model Details
- **Architecture:** YOLO11n
- **Task:** Object Detection (Potholes)
- **Framework:** Ultralytics YOLO (PyTorch)
- **Export Formats:** PyTorch (.pt) -> ONNX

## Training Configuration
- **Hardware:** Target RTX 4050 (CPU Fallback used)
- **Epochs:** 5
- **Batch Size:** 16
- **Image Size:** 640x640
- **AMP:** True

## Dataset Details
- **Classes:** 1 (Pothole)
- **Validation Set:** 133 images
- **Train/Val Split:** Configured in `data/processed/data.yaml`

## Performance Metrics
Based on the validation run after 5 epochs:
- **Validation mAP@0.5:** 0.6562
- **Validation mAP@0.5:0.95:** 0.3880

## Project Scripts
- **Training:** `src/train.py`
- **Validation:** `src/validate.py`
- **Inference:** `src/infer.py`
- **Export:** `src/export.py`

## Instructions for Use
1. **Train:** Run `.\venv\Scripts\python.exe src/train.py`
2. **Validate:** Run `.\venv\Scripts\python.exe src/validate.py`
3. **Infer:** Run `.\venv\Scripts\python.exe src/infer.py` to test on 5 validation images
4. **Export:** Run `.\venv\Scripts\python.exe src/export.py` to export to ONNX format
