import io
from typing import Dict, Any, Tuple
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

class IngestionAgent:
    """
    Validates incoming multi-modal requests, sanitizes inputs, 
    and extracts metadata (EXIF/GPS) from drone imagery.
    """

    def process_image(self, image_bytes: bytes) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Parses the image bytes, validates it as an image, and extracts metadata.
        Returns the PIL Image and a metadata dictionary.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))
            # Convert to RGB if needed (handles RGBA or other formats)
            if image.mode != 'RGB':
                image = image.convert('RGB')
                
            metadata = self._extract_metadata(image)
            return image, metadata
        except Exception as e:
            raise ValueError(f"Invalid image payload: {e}")

    def _extract_metadata(self, image: Image.Image) -> Dict[str, Any]:
        """
        Extracts EXIF and GPS data from the PIL Image if available.
        """
        metadata = {
            "format": image.format,
            "size": image.size,
            "mode": image.mode,
            "exif": {},
            "gps": {}
        }
        
        exif_data = image.getexif()
        if not exif_data:
            return metadata

        for tag_id, value in exif_data.items():
            tag = TAGS.get(tag_id, tag_id)
            # Handle GPS info specifically
            if tag == 'GPSInfo':
                for gps_tag_id in value:
                    gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                    metadata['gps'][gps_tag] = value[gps_tag_id]
            else:
                # Store general EXIF (skip large binary data like MakerNote)
                if isinstance(value, (int, float, str)) and len(str(value)) < 100:
                    metadata['exif'][tag] = value
                    
        return metadata
