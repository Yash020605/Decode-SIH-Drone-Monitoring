import cv2
import numpy as np
from PIL import Image

class EnhancerAgent:
    """
    Applies dynamic image preprocessing before inference (e.g., adaptive 
    histogram equalization, shadow correction, and contrast normalization) 
    to handle varying drone flight lighting conditions.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
        # Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization)
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def enhance_image(self, image: Image.Image) -> Image.Image:
        """
        Takes a PIL Image, converts it to OpenCV format, applies CLAHE on the 
        L channel (Lightness) in LAB color space to preserve colors, and returns 
        the enhanced PIL Image.
        """
        # Convert PIL Image to OpenCV format (numpy array)
        cv_image = np.array(image)
        # Convert RGB to BGR for OpenCV processing
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)

        # Convert to LAB color space
        lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Apply CLAHE to the L channel
        cl = self.clahe.apply(l_channel)

        # Merge the CLAHE enhanced L channel with the original A and B channels
        merged_lab = cv2.merge((cl, a_channel, b_channel))

        # Convert back to BGR, then to RGB
        enhanced_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
        enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

        # Return as PIL Image
        return Image.fromarray(enhanced_rgb)
