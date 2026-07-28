from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime
import uvicorn
import uuid

app = FastAPI(title="Raster Inference API", version="1.0.0")

# Setup CORS to allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict to frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

@app.post("/api/v1/infer")
async def infer_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        # TODO: Load ONNX model and run inference on the image bytes
        # For boilerplate, we'll return a mock detection
        
        mock_detection = {
            "timestamp": datetime.utcnow().isoformat(),
            "filename": file.filename,
            "image_size": [1920, 1080], # Mocked
            "detections": [
                {
                    "class_id": 0,
                    "class_name": "pothole",
                    "confidence": 0.92,
                    "bbox": [960, 540, 100, 150], # Mocked center x, center y, w, h
                    "severity": "high"
                }
            ],
            "inference_time_ms": 42
        }
        
        return JSONResponse(content=mock_detection)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
