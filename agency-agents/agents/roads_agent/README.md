# Roads Agent (agency-agents Integration)

**Roads Agent** is an autonomous sub-agent designed for the `agency-agents` orchestration framework. It encapsulates a highly optimized YOLO11n machine learning pipeline for detecting, classifying, and assessing the severity of road infrastructure faults (e.g., potholes) from aerial drone imagery.

## Overview
- **Agent Name:** Roads Agent
- **Version:** 1.0.0
- **Purpose:** Aerial road infrastructure analysis.
- **Engine:** Ultralytics YOLO11n & PyTorch/ONNX.

## Capabilities

### Inputs
- **`multipart/form-data`**: Processes API payloads containing raw images or frames.
- **`batch_folder_paths`**: Executes batch inference across local directories.

### Outputs
- Extracts **bounding box coordinates** (x_center, y_center, width, height).
- Provides **class confidence scores**.
- Derives a **severity categorization** (low, medium, high, critical) based on bounding box area and confidence.
- Standardized **JSON Export** matching the API contract.
- Self-executing **ONNX artifact export** for edge deployments.

## Dependencies

Ensure the following dependencies are installed in your Python environment:
```bash
pip install ultralytics opencv-python fastapi
```

## Quick-Start Example

To integrate the `RoadsAgent` into your own FastAPI routes or custom Python scripts:

```python
import json
from agents.roads_agent.agent import RoadsAgent

# Initialize the agent
agent = RoadsAgent(model_path="models/best.pt")

# Analyze a single image
result = agent.analyze_image("path/to/drone_image.jpg")

# View the JSON structure
print(json.dumps(result, indent=2))

# Export the weights to ONNX for edge hardware
agent.export_to_onnx(save_dir="models/edge/")
```

## Integration with `agency-agents`

This agent registers automatically via the `agent.yaml` configuration. The orchestrator can dynamically invoke this agent whenever the context requires visual road fault detection.
