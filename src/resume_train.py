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
        # Load the last checkpoint
        checkpoint_path = r"runs\detect\runs\detect\train_yolo11s_rdd-3\weights\last.pt"
        print(f"Resuming training from {checkpoint_path}...")
        model = YOLO(checkpoint_path)

        # Resume training
        model.train(resume=True)
        
        print("Training complete.")
    finally:
        stop_event.set()
        monitor_thread.join()

if __name__ == "__main__":
    main()
