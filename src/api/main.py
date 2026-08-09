from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from datetime import datetime
import os
import uvicorn
import sys
from pathlib import Path
import cv2
import asyncio
import json

# Setup path for orchestrator
sys.path.append(str(Path("agency-agents").resolve()))
from orchestration.orchestrator import PipelineOrchestrator
from reports import router as reports_router

app = FastAPI(title="Raster Inference API", version="1.0.0")

# Register routers
app.include_router(reports_router, prefix="/api/v1")

# Setup CORS to allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Orchestrator
orchestrator = PipelineOrchestrator()

# --- Connection Manager for WebSockets ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass

manager = ConnectionManager()

# --- Video Feed Global State ---
latest_frame_bytes = None
latest_telemetry = {}
background_task = None
video_writer = None
video_filepath = "static/latest_scan.mp4"

os.makedirs("static", exist_ok=True)

def draw_detections(frame, detections):
    """Utility to draw bounding boxes and labels on a cv2 frame."""
    for det in detections:
        bbox = det.get("bbox", [])
        if len(bbox) == 4:
            x_center, y_center, w, h = bbox
            x = int(x_center - w/2)
            y = int(y_center - h/2)
            w = int(w)
            h = int(h)
            
            # Determine color based on urgency_level
            color = (0, 255, 0) # Green for low
            if det.get("urgency_level") == "CRITICAL":
                color = (0, 0, 255) # Red for critical
            elif det.get("urgency_level") == "HIGH":
                color = (0, 165, 255) # Orange
                
            label = f"{det.get('class_name', 'unknown')} {det.get('confidence', 0):.2f}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, max(10, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

async def video_capture_loop():
    global latest_frame_bytes, latest_telemetry, video_writer
    
    cap = cv2.VideoCapture(0)
    # Prevent latency buildup by setting buffer size to 1
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    while True:
        # yield to event loop
        await asyncio.sleep(0.01)
        
        # Read the latest frame off the main async loop to avoid blocking
        ret, frame = await asyncio.to_thread(cap.read)
        if not ret or frame is None:
            continue
            
        # Encode original frame to bytes to pass to orchestrator
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes_for_infer = buffer.tobytes()
        
        try:
            # We process using 'all' domain to catch everything across models
            response = await orchestrator.process_payload_async(frame_bytes_for_infer, domain_target="all")
            detections = response.get("inference", {}).get("detections", [])
            
            latest_telemetry = {
                "timestamp": datetime.utcnow().isoformat(),
                "detections": detections,
            }
            
            # Broadcast telemetry to WebSockets in real-time
            await manager.broadcast(latest_telemetry)
            
            # Draw bounding boxes on the frame
            drawn_frame = draw_detections(frame, detections)
            
            # Encode drawn frame to JPEG
            _, out_buffer = cv2.imencode('.jpg', drawn_frame)
            latest_frame_bytes = out_buffer.tobytes()
            
            # Record to video file
            if video_writer is None:
                h, w, _ = drawn_frame.shape
                # Using mp4v codec for MP4 export
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(video_filepath, fourcc, 15.0, (w, h))
            
            video_writer.write(drawn_frame)
            
        except Exception as e:
            print(f"Inference error in video loop: {e}")

@app.on_event("startup")
async def startup_event():
    global background_task
    # Start the video capture loop in the background
    background_task = asyncio.create_task(video_capture_loop())

@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

# --- REST and Streaming Endpoints ---

async def gen_frames():
    global latest_frame_bytes
    while True:
        if latest_frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame_bytes + b'\r\n')
        await asyncio.sleep(0.033) # throttle to ~30 FPS output

@app.get("/api/v1/video-feed")
async def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/v1/download-video")
async def download_video():
    if not os.path.exists(video_filepath):
        raise HTTPException(status_code=404, detail="No scan video available.")
    return FileResponse(video_filepath, media_type="video/mp4", filename="latest_scan.mp4")

@app.websocket("/api/v1/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive, listen for ping/messages
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.post("/api/v1/infer")
async def infer_image(
    file: UploadFile = File(...),
    domain: str = "infrastructure"
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    valid_domains = ["roads", "infrastructure", "rail", "all"]
    if domain not in valid_domains:
        raise HTTPException(status_code=400, detail=f"Invalid domain. Must be one of {valid_domains}")

    try:
        contents = await file.read()
        response = await orchestrator.process_payload_async(contents, domain_target=domain)
        result = {
            "inference_results": response.get("inference", {}).get("detections", []),
            "exif_metadata": response.get("metadata", {}),
            "volumetric_depth_map": response.get("volumetric_depth_map", "")
        }
        result["exif_metadata"]["filename"] = file.filename
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
