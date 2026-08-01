import cv2
import json
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
from typing import Union, List, Dict, Any

class RoadsAgent:
    """
    Autonomous aerial road infrastructure analysis and fault detection agent utilizing YOLO11s (Multi-Class).
    """
    
    def __init__(self, model_path: str = "models/roads_v2.onnx"):
        """
        Initializes the agent and loads the ONNX or PyTorch weights.
        """
        self.model_path = model_path
        # Fallback to YOLO11s if model doesn't exist for demo purposes
        try:
            self.model = YOLO(model_path)
        except Exception:
            self.model = YOLO("yolo11s.pt") 

    def _categorize_severity(self, bbox: List[float], conf: float) -> str:
        """
        Calculates severity based on the area of the bounding box and confidence score.
        """
        # bbox format: [x_center, y_center, width, height]
        area = bbox[2] * bbox[3]
        if area > 50000 and conf > 0.8:
            return "critical"
        elif area > 20000 and conf > 0.6:
            return "high"
        elif area > 5000:
            return "medium"
        else:
            return "low"

    def analyze_image(self, image_source: Union[str, Path, Any]) -> Dict[str, Any]:
        """
        Executes inference on a single image (from file path or multipart form payload) 
        and formats the output to the established API contract.
        """
        # Execute YOLO inference
        results = self.model.predict(source=image_source, save=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                coords = box.xywh[0].tolist() # x_center, y_center, w, h
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(c, 2) for c in coords],
                    "severity": self._categorize_severity(coords, conf)
                })

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "detections": detections,
            "inference_time_ms": sum(r.speed['inference'] for r in results) if results else 0
        }
        
    def export_to_onnx(self, save_dir: str = "models/"):
        """
        Exports the current model to ONNX format.
        """
        path = self.model.export(format="onnx")
        print(f"Model exported to ONNX format at: {path}")
        return path

if __name__ == "__main__":
    # Quick-start execution example
    agent = RoadsAgent()
    # Dummy run on a sample image
    # result = agent.analyze_image("data/sample/test_road.jpg")
    # print(json.dumps(result, indent=2))
    print("Roads Agent initialized and ready for deployment.")
