from typing import Dict, Any

def get_urgency(score: float) -> str:
    """Helper to return an urgency string based on score."""
    if score >= 8.0:
        return "CRITICAL"
    elif score >= 5.0:
        return "MEDIUM"
    else:
        return "LOW"

def calculate_severity_math(confidence: float, bbox_area_ratio: float, depth_variance: float = 0.5) -> float:
    """
    The math should weight YOLO confidence (40%), relative bounding box size (40%), and depth (20%) 
    to output a scale from 1.0 to 10.0.
    """
    # Normalize inputs to 0-1
    conf_norm = max(0.0, min(1.0, confidence))
    area_norm = max(0.0, min(1.0, bbox_area_ratio))
    depth_norm = max(0.0, min(1.0, depth_variance))
    
    # Calculate weighted score (0 to 1)
    weighted_score = (conf_norm * 0.40) + (area_norm * 0.40) + (depth_norm * 0.20)
    
    # Scale from 1.0 to 10.0
    score = (weighted_score * 9.0) + 1.0
    return round(score, 2)

def calculate_severity(anomaly_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Wrapper to handle the dictionary format from the orchestrator and apply the new math.
    """
    confidence = float(anomaly_data.get("confidence", 0.0))
    
    bbox = anomaly_data.get("bbox", [0, 0, 0, 0])
    image_size = anomaly_data.get("image_size", {"width": 960, "height": 960})
    image_w = image_size.get("width", 960) if isinstance(image_size, dict) else 960
    image_h = image_size.get("height", 960) if isinstance(image_size, dict) else 960
    
    try:
        # Check if bbox is [x, y, w, h] or [x1, y1, x2, y2]. Let's assume [x, y, w, h]
        # or [x1, y1, x2, y2]. Infrastructure agent uses [x, y, w, h] as center_x, center_y, w, h
        w, h = bbox[2], bbox[3]
        area_ratio = max(0.0, (w * h) / (image_w * image_h))
    except (IndexError, TypeError):
        area_ratio = 0.0
        
    depth_variance = float(anomaly_data.get("mean_depth", 0.5))
    
    score = calculate_severity_math(confidence, area_ratio, depth_variance)
    urgency = get_urgency(score)
    
    return {
        "score": score,
        "urgency": urgency
    }
