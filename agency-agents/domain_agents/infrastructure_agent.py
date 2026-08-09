import cv2
import numpy as np
import onnxruntime as ort
from typing import Dict, Any, Union
from pathlib import Path
import time
from datetime import datetime

class InfrastructureAgent:
    """
    Autonomous infrastructure analysis agent utilizing ONNX Runtime for bridge and structural crack detection.
    """
    
    def __init__(self, model_path: str = "agency-agents/orchestration/models/yolo11s_infrastructure.onnx"):
        """
        Initializes the agent and loads the ONNX weights.
        """
        self.model_path = str(Path(model_path).resolve())
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        
        try:
            self.session = ort.InferenceSession(self.model_path, providers=providers)
        except Exception as e:
            print(f"Failed to load ONNX model at {self.model_path}: {e}")
            self.session = None
            
        self.labels = {
            0: "bridge_crack",
            1: "concrete_spalling",
            2: "structural_defect"
        }
        
    def _preprocess(self, image: Union[bytes, np.ndarray, Any]) -> tuple:
        if isinstance(image, bytes):
            nparr = np.frombuffer(image, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            img = image
            
        img_resized = cv2.resize(img, (960, 960))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        img_chw = np.transpose(img_rgb, (2, 0, 1))
        img_tensor = np.expand_dims(img_chw, axis=0).astype(np.float32) / 255.0
        return img_tensor, img.shape

    def analyze_image(self, image_source: Union[bytes, np.ndarray, Any]) -> Dict[str, Any]:
        """
        Executes inference on a single image and formats the output to the established API contract.
        """
        start_time = time.time()
        
        detections = []
        if self.session is not None:
            input_tensor, orig_shape = self._preprocess(image_source)
            orig_h, orig_w = orig_shape[:2]
            
            input_name = self.session.get_inputs()[0].name
            
            outputs = self.session.run(None, {input_name: input_tensor})
            output = outputs[0][0]
            output = np.transpose(output)
            
            boxes = []
            scores_list = []
            class_ids = []
            
            for row in output:
                box = row[:4]
                scores = row[4:]
                class_id = np.argmax(scores)
                conf = scores[class_id]
                
                # Filter bounding boxes by confidence threshold (default 0.35)
                if conf > 0.35:
                    x_c, y_c, w, h = box
                    x = x_c - w/2
                    y = y_c - h/2
                    boxes.append([float(x), float(y), float(w), float(h)])
                    scores_list.append(float(conf))
                    class_ids.append(int(class_id))
            
            if boxes:
                indices = cv2.dnn.NMSBoxes(boxes, scores_list, 0.35, 0.45)
                if len(indices) > 0:
                    for i in indices.flatten():
                        x, y, w, h = boxes[i]
                        x_c = (x + w/2) / 960.0 * orig_w
                        y_c = (y + h/2) / 960.0 * orig_h
                        w = w / 960.0 * orig_w
                        h = h / 960.0 * orig_h
                        
                        label = self.labels.get(class_ids[i], "unknown")
                        
                        detections.append({
                            "class_id": class_ids[i],
                            "class_name": label,
                            "confidence": round(scores_list[i], 4),
                            "bbox": [round(x_c, 2), round(y_c, 2), round(w, 2), round(h, 2)]
                        })
                    
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "detections": detections,
            "inference_time_ms": round(inference_time_ms, 2)
        }
