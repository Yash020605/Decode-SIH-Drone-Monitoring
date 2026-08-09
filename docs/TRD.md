# Technical Requirements Document (TRD)
**Project Name:** Raster (Decode SIH Drone Project)

## 1. System Architecture Overview
The Raster platform is built on a decoupled, modular architecture consisting of a Python-based FastAPI inference backend and a React/Next.js frontend visualization dashboard.

## 2. Backend Architecture (Multi-Agent Inference)
### 2.1. Ingestion Agent (`ingestion_agent.py`)
*   **Role:** Request validation and metadata extraction.
*   **Implementation:** Utilizes `PIL.ExifTags` to parse embedded GPS coordinates and capture timestamps from drone imagery. Standardizes image inputs to RGB format.

### 2.2. Enhancer Agent (`enhancer_agent.py`)
*   **Role:** Dynamic image preprocessing.
*   **Implementation:** Utilizes `opencv-python-headless` to apply CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L-channel of the LAB color space. This prevents aggressive drone shadows from obscuring anomalies.

### 2.3. Pipeline Orchestrator (`orchestrator.py`)
*   **Role:** State routing and parallel execution.
*   **Implementation:** 
    *   Uses Python's `asyncio.to_thread()` to farm out heavy ML workloads to parallel thread pools.
    *   Because the underlying ONNX Runtime executes in C++ and releases the Python GIL, this allows true parallel GPU execution of both the Detection and Depth models on the RTX 4050.

### 2.4. Domain Agents (ML Models)
*   **Detection Agent (`RoadsAgent`):** Powered by YOLO11s. Trained at 960p resolution with heavy augmentations. Weights exported to ONNX format.
*   **Volumetric Agent (`DepthAgent`):** Powered by MiDaS v2.1 small. Standardizes inputs to 256x256 BGR, normalizes to ImageNet stats, and outputs an inverse depth map.
*   **Serialization:** The raw numpy array from the Depth Agent is compressed into an in-memory grayscale PNG and encoded as a Base64 data URI to maintain sub-100ms API payloads.

## 3. Frontend Architecture (3D Digital Twin)
### 3.1. Framework
*   Built on Next.js 14+ (App Router) using React server and client components.
*   State management via Zustand; Styling via Tailwind CSS.

### 3.2. Rendering Engine (`TelemetryMap3D.tsx`)
*   **Base Map:** Rendered using `react-map-gl` pointing to Mapbox's `dark-v11` style.
*   **Volumetric Overlays:** Rendered using `deck.gl`. Specifically, the `ColumnLayer` maps 2D anomaly coordinates into extruded 3D hexagonal pillars.
*   **Data Binding:** Pillar elevation is bound to the ML model's `confidence` score. Color is bound to the inferred `domain` class.

## 4. Hardware Constraints & Tuning
*   **Target Hardware:** RTX 4050 Laptop GPU (6GB VRAM).
*   **Training Safeguards:** PyTorch DataLoader `workers=0` (to prevent system RAM duplication leaks), mixed-precision training (`amp=True`), and micro-batching (`batch=2`) combined with gradient accumulation.
