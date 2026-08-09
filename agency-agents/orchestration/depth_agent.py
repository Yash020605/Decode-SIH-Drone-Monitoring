import os
import cv2
import numpy as np
from PIL import Image
import base64
import io

try:
    import onnxruntime as ort
except ImportError:
    ort = None

class DepthAgent:
    """
    Performs Monocular Depth Estimation using an ONNX-compatible model
    (e.g., MiDaS v2.1 small). Expects the input image to be a PIL Image 
    (from the Enhancer Agent).
    """

    def __init__(self, model_path: str, providers=None):
        self.model_path = model_path
        self.session = None
        
        if ort:
            # Default fallback if not provided
            if providers is None:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            try:
                self.session = ort.InferenceSession(self.model_path, providers=providers)
            except Exception as e:
                print(f"Warning: Failed to load ONNX model at {self.model_path}: {e}")
        else:
            print("Warning: onnxruntime is not installed.")

    def estimate_depth(self, image: Image.Image) -> str:
        """
        Estimates the depth map from the given image and returns a 
        base64 encoded PNG string.
        """
        if not self.session:
            # Return empty base64 string if model isn't loaded (placeholder logic)
            return ""

        # 1. Preprocessing (MiDaS v2.1 small expects 256x256, BGR, ImageNet normalization)
        # Convert PIL (RGB) to OpenCV (BGR)
        img_np = np.array(image)
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        elif img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif img_np.shape[2] == 4:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
            
        # Resize to 256x256
        input_size = (256, 256)
        img_resized = cv2.resize(img_np, input_size, interpolation=cv2.INTER_CUBIC)
        
        # Normalize to [0, 1]
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # ImageNet Normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_normalized = (img_normalized - mean) / std
        
        # Change data layout from HWC to CHW
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        
        # Add batch dimension: NCHW
        input_tensor = np.expand_dims(img_transposed, axis=0)
        
        # 2. Inference
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name
        
        result = self.session.run([output_name], {input_name: input_tensor})
        depth_map = result[0][0] # Shape: (256, 256)
        
        # 3. Postprocessing
        # Normalize depth map to 0-255 uint8
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        
        if depth_max - depth_min > 0:
            depth_normalized = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth_map)
            
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)
        
        # We don't resize back to 960p because sending a massive base64 string 
        # is slow. 256x256 is perfect for the Deck.gl TerrainLayer.
        
        # 4. Serialization
        pil_depth = Image.fromarray(depth_uint8)
        buffer = io.BytesIO()
        pil_depth.save(buffer, format="PNG")
        base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return base64_str
