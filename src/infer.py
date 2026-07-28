import os
import glob
from ultralytics import YOLO

def main():
    model_path = "runs/detect/runs/detect/train_yolo11n/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Model path {model_path} does not exist.")
        return

    model = YOLO(model_path)
    
    val_images_dir = "data/processed/images/val"
    if not os.path.exists(val_images_dir):
        print(f"Validation images directory {val_images_dir} does not exist.")
        return
        
    image_paths = glob.glob(os.path.join(val_images_dir, "*.png"))
    if not image_paths:
        print("No images found in validation directory.")
        return
        
    # Take up to 5 images for inference
    sample_images = image_paths[:5]
    print(f"Running inference on {len(sample_images)} images...")
    
    # Run inference and save results
    results = model(sample_images, save=True, project="runs/detect", name="infer_yolo11n")
    print("Inference complete.")

if __name__ == "__main__":
    main()
