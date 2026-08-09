# Product Requirements Document (PRD)
**Project Name:** Raster (Decode SIH Drone Project)
**Version:** 1.0.0
**Status:** In Development

## 1. Executive Summary
Raster is an advanced aerial telemetry platform designed to process high-resolution drone footage and generate live, interactive 3D digital twins of infrastructure environments. The system identifies structural anomalies (such as potholes, road cracks, and manhole defects) and projects them into a volumetric Mapbox/Deck.gl environment, providing command-center operators with unparalleled situational awareness.

## 2. Target Audience
*   **Municipal Planners & Civil Engineers:** For assessing road conditions and prioritizing maintenance.
*   **Infrastructure Security Teams:** For surveying critical sectors (railways, bridges, pipelines) for anomalies.
*   **Drone Fleet Operators:** Providing a seamless dashboard to upload and monitor flight telemetry.

## 3. Core Objectives
1.  **High-Accuracy Defect Detection:** Achieve high precision in detecting fine-grained anomalies (e.g., linear cracks) that are notoriously difficult to spot from aerial altitudes.
2.  **Volumetric Visualization:** Evolve beyond 2D flat maps by generating a 3D digital twin where anomaly severity/confidence is represented volumetrically.
3.  **Real-Time Processing:** Ensure the entire ingestion, enhancement, and dual-inference pipeline remains under a strict 100ms latency threshold per frame to support real-time drone streaming.

## 4. Key Features & Requirements
### 4.1. Upstream Ingestion & Enhancement
*   **Multi-Modal Upload:** Support batch uploads of high-resolution images.
*   **Metadata Extraction:** Automatically extract EXIF data (timestamps, GPS coordinates) from drone images.
*   **Dynamic Image Correction:** Automatically correct exposure and contrast (specifically targeting harsh shadows and overexposed highlights common in drone footage) before inference.

### 4.2. Multi-Agent Inference Engine
*   **Domain-Specific Detection:** Support specialized models for different environments (e.g., `RoadsAgent` for potholes/cracks, `InfrastructureAgent`, `RailAgent`).
*   **Depth Estimation:** Generate a normalized inverse depth map for every frame to provide 3D volumetric context to the 2D bounding boxes.

### 4.3. Interactive 3D Dashboard (Command Center)
*   **Digital Twin Rendering:** A sleek, dark-mode 3D map environment.
*   **Visual Hierarchies:** Anomalies are represented as extruded 3D hexagonal pillars. Color denotes the domain (Roads, Rail, etc.), and height denotes the AI's confidence score.
*   **Interactive Tooltips:** Users can hover over extruded anomalies to view exact coordinates, anomaly ID, and confidence percentage.

## 5. Success Metrics
*   **mAP@0.5 (Mean Average Precision):** >60% across all anomaly classes (achieved 61.1%).
*   **Crack Detection Accuracy:** >35% specifically for fine-grained linear cracks (achieved 38.3%).
*   **Pipeline Latency:** <100ms processing time per frame on an RTX 4050 GPU architecture.
