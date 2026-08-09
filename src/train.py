import os
import torch
import psutil
import threading
import time
from ultralytics import YOLO

def monitor_resources(stop_event):
    """
    Background thread to monitor system resources.
    Ensures the laptop CPU and RAM aren't redlining during intensive, high-resolution YOLO training.
    """
    while not stop_event.is_set():
        cpu = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory().percent
        print(f"[Resource Monitor] CPU: {cpu}% | RAM: {mem}%")
        time.sleep(15)

def main():
    # ---------------------------------------------------------
    # 1. Hardware Safety & Monitoring Setup
    # ---------------------------------------------------------
    stop_event = threading.Event()
    monitor_thread = threading.Thread(target=monitor_resources, args=(stop_event,))
    monitor_thread.start()

    try:
        print("Initializing Advanced YOLO11s Model Training...")
        # Load the YOLO11s architecture
        model = YOLO("yolo11s.pt")

        # Automatically select the RTX GPU if available
        device = 0 if torch.cuda.is_available() else "cpu"
        print(f"Using device: {'GPU (RTX 4050)' if device == 0 else 'CPU'}")

        # ---------------------------------------------------------
        # 2. Advanced Hyperparameter Strategy & Loss Tuning
        # ---------------------------------------------------------
        print("Starting advanced training for crack detection optimization...")
        results = model.train(
            # --- Dataset & Basic Config ---
            data="data/processed/data.yaml",
            project="runs/detect",
            name="train_yolo11s_advanced",
            epochs=100,         # Extended epochs for complex feature convergence
            
            # --- Extreme VRAM & Thermal Protection (RTX 4050 Safe) ---
            imgsz=960,          # Boosted resolution to capture fine-grained linear crack features
            batch=2,            # Micro-batching to prevent OOM errors at 960p resolution on 6GB VRAM
            amp=True,           # Automatic Mixed Precision (AMP) to save memory bandwidth
            workers=0,          # Set to 0 to prevent RAM duplication and silent OS kills
            cache=False,        # Explicitly disable caching to save system RAM
            device=device,
            
            # --- Advanced Optimizer & Scheduler Tuning ---
            optimizer="AdamW",  # Optimal weight decay handling
            lr0=0.001,          # Starting learning rate
            cos_lr=True,        # Cosine annealing scheduler for smooth descent
            warmup_epochs=5,    # Extended warmup to stabilize early gradient updates
            warmup_momentum=0.8,# Aggressive warmup momentum
            patience=25,        # Very patient early stopping to allow delayed convergence on cracks
            
            # --- Specialized Loss Function Tuning ---
            box=7.5,            # Heavily penalize bounding box coordinate errors (forces tight boxes on cracks)
            cls=1.0,            # Standard classification loss weight
            dfl=1.5,            # Distribution Focal Loss: Helps with fine-grained localization of blurry edges
            
            # --- Advanced Augmentation Strategy ---
            mosaic=1.0,         # Heavy mosaic forces the model to learn partial/cut-off cracks
            mixup=0.15,         # Mixup blending to force regularization
            copy_paste=0.1,     # Copy-paste augmentation (great for rare/small classes)
            scale=0.5,          # Heavy scale augmentation to simulate varying drone altitudes
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4
        )
        print("Advanced training complete.")
    
    except Exception as e:
        print(f"Training failed with error: {e}")
    finally:
        # Ensure the monitoring thread is safely shut down
        stop_event.set()
        monitor_thread.join()

if __name__ == "__main__":
    main()
