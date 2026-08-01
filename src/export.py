from ultralytics import YOLO

def main():
    model_path = r"runs\detect\runs\detect\train_yolo11s_rdd-3\weights\best.pt"
    print(f"Loading {model_path}...")
    model = YOLO(model_path)
    
    print("Exporting to ONNX format...")
    # Export to ONNX
    path = model.export(format="onnx")
    print(f"Export completed successfully. Saved to: {path}")

if __name__ == "__main__":
    main()
