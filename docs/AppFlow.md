# Application Flow & Architecture Diagram
**Project Name:** Raster (Decode SIH Drone Project)

The following diagram illustrates the end-to-end telemetry pipeline, tracing the path of a raw drone image from ingestion to its final 3D representation in the command center dashboard.

## Pipeline Architecture

```mermaid
graph TD
    %% Frontend Entry
    subgraph Frontend["Next.js Command Center (Client)"]
        Upload["Drone Image Upload"]
        Dashboard["3D Digital Twin Dashboard"]
        DeckGL["Deck.gl / Mapbox WebGL Engine"]
        
        Upload --> |"POST /api/v1/infer (Multipart)"| FastAPI
        Dashboard --> DeckGL
    end

    %% Backend API Layer
    subgraph Backend["FastAPI Backend (Server)"]
        FastAPI["API Router (main.py)"]
        Orchestrator["Pipeline Orchestrator (orchestrator.py)"]
        
        FastAPI --> Orchestrator
    end

    %% Orchestration Layer
    subgraph Agents["Multi-Agent Orchestration Layer"]
        Ingestion["Ingestion Agent (Metadata/EXIF Extraction)"]
        Enhancer["Enhancer Agent (OpenCV CLAHE)"]
        
        Orchestrator --> Ingestion
        Ingestion --> Enhancer
    end

    %% Parallel Inference Execution
    subgraph Inference["Parallel GPU Execution (asyncio.to_thread)"]
        Domain["Domain Agent (YOLO11s ONNX)"]
        Depth["Depth Agent (MiDaS ONNX)"]
        
        Enhancer --> |"Enhanced Tensor"| Domain
        Enhancer --> |"Enhanced Tensor"| Depth
    end

    %% Data Aggregation & Return
    subgraph Response["Payload Construction"]
        Aggr["Aggregate Results"]
        JSON["JSON Response"]
        
        Domain --> |"Bounding Boxes & Confidences"| Aggr
        Depth --> |"Base64 PNG Depth Map"| Aggr
        Aggr --> JSON
    end
    
    %% Return flow
    JSON --> |"Return to Client"| Dashboard
    
    %% Styling
    classDef agent fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff;
    classDef model fill:#451a03,stroke:#f59e0b,stroke-width:2px,color:#fff;
    classDef frontend fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#fff;
    
    class Ingestion,Enhancer,Orchestrator agent;
    class Domain,Depth model;
    class Upload,Dashboard,DeckGL frontend;
```

## Flow Description

1. **Upload Phase:** A drone operator uploads images to the Next.js frontend, which posts multipart form data to the FastAPI backend.
2. **Ingestion & Prep:** The `PipelineOrchestrator` receives the bytes and routes them to the `IngestionAgent` to extract GPS data, followed by the `EnhancerAgent` to normalize harsh lighting.
3. **Parallel GPU Processing:** The enhanced image tensor is duplicated and sent into two threads simultaneously. Because ONNX drops the Python GIL, the `RoadsAgent` (YOLO) and `DepthAgent` (MiDaS) process the tensors in parallel on the RTX 4050 GPU.
4. **Aggregation:** The YOLO bounding box data and the MiDaS depth map (compressed to a Base64 PNG) are merged into a single JSON payload.
5. **3D Visualization:** The Next.js dashboard receives the payload. Bounding boxes are fed into Deck.gl's `ColumnLayer` for extruded rendering, and the Base64 depth map is passed to the `TerrainLayer` to render a 3D topographic mesh.
