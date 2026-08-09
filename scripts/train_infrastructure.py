import os
import shutil
from pathlib import Path
from ultralytics import YOLO

def main():
    # Define paths
    project_root = Path(__file__).parent.parent.resolve()
    data_yaml = project_root / "datasets" / "bridges" / "data.yaml"
    target_onnx_dir = project_root / "agency-agents" / "orchestration" / "models"
    target_onnx_dir.mkdir(parents=True, exist_ok=True)
    target_onnx_path = target_onnx_dir / "yolo11s_infrastructure.onnx"

    print("Initializing YOLO11s model...")
    model = YOLO("yolo11s.pt")

    print(f"Starting training with dataset: {data_yaml}")
    # Train the model with strict VRAM safety parameters for 6GB GPU
    results = model.train(
        data=str(data_yaml),
        epochs=100,
        patience=15,
        imgsz=960,
        batch=4,
        amp=True,
        workers=0,
        device=0,
        project="raster_infrastructure",
        name="yolo11s_infra_run1"
    )

    print("Training complete. Evaluating validation metrics...")
    # Evaluate validation metrics
    metrics = model.val()
    print(f"mAP@0.5: {metrics.box.map50}")
    print(f"mAP@0.5:0.95: {metrics.box.map}")

    print("Exporting best checkpoint to ONNX...")
    # Best model weights are automatically saved in the run directory
    best_model_path = Path(model.ckpt_path) if hasattr(model, 'ckpt_path') and model.ckpt_path else Path(results.save_dir) / "weights" / "best.pt"
    
    # Reload best model to ensure we export the correct weights
    best_model = YOLO(str(best_model_path))
    
    exported_path = best_model.export(
        format="onnx", 
        imgsz=960, 
        dynamic=False, 
        simplify=True
    )

    print(f"Moving exported ONNX model from {exported_path} to {target_onnx_path}...")
    shutil.move(exported_path, str(target_onnx_path))
    print("Done! Infrastructure Agent model is ready for deployment.")

if __name__ == "__main__":
    main()
