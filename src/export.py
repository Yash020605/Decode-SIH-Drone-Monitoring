import os
from ultralytics import YOLO

def main():
    model_path = "runs/detect/runs/detect/train_yolo11n/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model path {model_path} does not exist.")
        return

    model = YOLO(model_path)
    
    print("Exporting model to ONNX format...")
    success = model.export(format="onnx")
    print(f"Export finished. Result: {success}")

if __name__ == "__main__":
    main()
