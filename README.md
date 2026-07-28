# Raster - The Aerial Analyst

**Raster** is an automated aerial road condition monitoring platform. By processing drone-captured road imagery through an optimized YOLO11n edge-deployed ML model, the platform radically reduces manual inspection overhead, enabling proactive road maintenance and faster response times for Municipal Infrastructure Engineers and City Planners.

## Features

- **High-Speed Inference Pipeline:** End-to-end pipeline processing images through an Ultralytics YOLO11n ONNX runtime for edge-compatible, sub-100ms inference.
- **Command-Center Dashboard:** A Next.js frontend featuring a "darkwear" aesthetic optimized for field operations, complete with drag-and-drop batch upload zones.
- **Real-Time Visualization:** Interactive canvas rendering bounding boxes and confidence intervals directly over detected potholes.
- **Fault Analytics:** Automated categorization of fault severity based on bounding box size and model confidence.

## Project Structure

```text
Decode SIH Drone Project/
├── data/
│   ├── raw/                 # Raw Kaggle andrewmvd/pothole-detection dataset
│   └── processed/           # YOLO formatted annotations and data.yaml
├── models/                  # Exported ONNX weights and PyTorch checkpoints
├── notebooks/               # Jupyter notebooks for EDA and testing
├── raster-frontend/         # Next.js App Router frontend dashboard
│   ├── src/app/             # Main dashboard views
│   └── src/components/      # UI components (UploadZone, ResultsViewer, MetricsGrid)
└── src/
    ├── api/                 # FastAPI backend for model inference
    ├── train.py             # YOLO11n training script
    ├── validate.py          # Metrics evaluation (mAP) script
    ├── infer.py             # Visual bounding box overlay testing
    └── export.py            # PyTorch to ONNX export script
```

## Setup & Installation

### 1. Python Environment & Backend
Ensure you have Python 3.11+ installed. Create a virtual environment and install the required machine learning dependencies.

```bash
python -m venv venv
.\venv\Scripts\activate
pip install ultralytics fastapi uvicorn python-multipart
```

### 2. Frontend Dashboard
Navigate to the frontend directory and install the Node modules.

```bash
cd raster-frontend
npm install
```

## Running the Application

To run the full stack locally, you will need two terminal windows.

**1. Start the FastAPI Inference Server:**
From the root directory:
```bash
.\venv\Scripts\activate
python -m uvicorn src.api.main:app --reload --port 8000
```

**2. Start the Next.js UI:**
From the `raster-frontend` directory:
```bash
npm run dev
```

Navigate to `http://localhost:3000` in your browser to access the Raster Command Center.
