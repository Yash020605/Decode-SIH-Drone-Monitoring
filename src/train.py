import os
from ultralytics import YOLO
import psutil
import threading
import time

def monitor_resources(stop_event):
    while not stop_event.is_set():
        cpu = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory().percent
        print(f"[Resource Monitor] CPU: {cpu}% | RAM: {mem}%")
        time.sleep(10)

def main():
    # Start resource monitor
    stop_event = threading.Event()
    monitor_thread = threading.Thread(target=monitor_resources, args=(stop_event,))
    monitor_thread.start()

    try:
        # Load a model
        model = YOLO("yolo11s.pt")

        # Train the model
        print("Starting training...")
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
        results = model.train(
            data="data/processed/data.yaml",
            epochs=5,
            imgsz=640,
            device=device,
            amp=True,
            batch=4,
            workers=2,
            project="runs/detect",
            name="train_yolo11s_rdd"
        )
        print("Training complete.")
    finally:
        stop_event.set()
        monitor_thread.join()

if __name__ == "__main__":
    main()
