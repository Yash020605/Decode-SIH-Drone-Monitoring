import os
from ultralytics import YOLO

def main():
    # Model initialization
    model = YOLO('yolo11s.pt')
    
    # Path to yaml
    yaml_path = r"C:\Users\Yash\Desktop\Intership\TechGeek(Agentic AI)\Projects\Decode SIH Drone Project\datasets\rail\data.yaml"
    
    # Train
    results = model.train(
        data=yaml_path,
        imgsz=960,
        batch=4,
        amp=True,
        workers=0,
        device=0,
        epochs=50,
        patience=15
    )
    
    # Export
    export_path = r"C:\Users\Yash\Desktop\Intership\TechGeek(Agentic AI)\Projects\Decode SIH Drone Project\agency-agents\orchestration\models\yolo11s_rail.onnx"
    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    
    # Ultralytics exports the model and returns the file path.
    exported_file = model.export(format='onnx')
    
    import shutil
    shutil.copy(exported_file, export_path)
    print(f"Model exported to {export_path}")

if __name__ == "__main__":
    main()
