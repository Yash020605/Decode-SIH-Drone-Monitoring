import os
from ultralytics import YOLO
import json

def main():
    model_path = r"runs\detect\runs\detect\train_yolo11s_rdd-3\weights\best.pt"
    if not os.path.exists(model_path):
        print(f"Model path {model_path} does not exist.")
        return

    model = YOLO(model_path)
    
    print("Starting validation...")
    metrics = model.val(data="data/processed/data.yaml")
    
    map50 = metrics.box.map50
    map50_95 = metrics.box.map
    
    print(f"Validation mAP@0.5: {map50}")
    print(f"Validation mAP@0.5:0.95: {map50_95}")
    
    metrics_dict = {
        "mAP50": map50,
        "mAP50_95": map50_95
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics_dict, f)

if __name__ == "__main__":
    main()
