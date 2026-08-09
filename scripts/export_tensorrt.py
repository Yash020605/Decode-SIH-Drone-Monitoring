import os
import subprocess
from pathlib import Path
import platform
from ultralytics import YOLO

def export_yolo_to_tensorrt():
    """
    Exports the YOLO11s ONNX model to TensorRT Engine format using FP16.
    Optimized for RTX 4050.
    """
    print("Starting YOLO11s TensorRT export...")
    try:
        model_path = "agency-agents/agents/roads_agent/models/roads_v2.pt" # Assuming we start from .pt for cleaner export
        
        # If PT doesn't exist but ONNX does, Ultralytics can try to load ONNX, 
        # but standard pipeline usually exports PT directly to engine.
        if not os.path.exists(model_path):
            print(f"Warning: {model_path} not found. Attempting to convert ONNX directly if supported by YOLO...")
            model_path = "agency-agents/agents/roads_agent/models/roads_v2.onnx"
            
        if not os.path.exists(model_path):
            print("Error: Could not find YOLO model file.")
            return

        model = YOLO(model_path)
        # Export with FP16 Half precision on GPU 0
        model.export(format="engine", half=True, device=0, imgsz=960)
        print("✅ YOLO TensorRT Export complete.")
    except Exception as e:
        print(f"❌ Failed to export YOLO to TensorRT: {e}")

def export_midas_to_tensorrt():
    """
    Converts MiDaS v2.1 ONNX to TensorRT Engine via trtexec CLI (assuming trtexec is in PATH).
    """
    print("Starting MiDaS TensorRT export...")
    onnx_path = Path("agency-agents/orchestration/models/midas_v21_small_256.onnx").resolve()
    engine_path = Path("agency-agents/orchestration/models/midas_v21_small_256.engine").resolve()
    
    if not onnx_path.exists():
        print("Error: MiDaS ONNX model not found.")
        return
        
    print(f"Converting {onnx_path.name} via trtexec...")
    try:
        # Build trtexec command
        # --fp16 enables half precision for 2x throughput on RTX 4050
        cmd = [
            "trtexec",
            f"--onnx={str(onnx_path)}",
            f"--saveEngine={str(engine_path)}",
            "--fp16",
            "--workspace=4096" # 4GB workspace for compilation
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ MiDaS TensorRT Export complete.")
        else:
            print("❌ trtexec failed. Do you have TensorRT installed and in your PATH?")
            print("trtexec stderr:", result.stderr[-500:])
            
    except FileNotFoundError:
        print("❌ trtexec command not found. Ensure NVIDIA TensorRT bin directory is in your system PATH.")
    except Exception as e:
        print(f"❌ Failed to export MiDaS to TensorRT: {e}")

if __name__ == "__main__":
    print("--- RTX 4050 TENSORRT OPTIMIZATION PIPELINE ---")
    export_yolo_to_tensorrt()
    export_midas_to_tensorrt()
    print("-----------------------------------------------")
