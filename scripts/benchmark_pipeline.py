import sys
import time
import asyncio
from pathlib import Path
from PIL import Image
import io
import numpy as np

# Ensure orchestrator can be imported
sys.path.append(str(Path(__file__).parent.parent.resolve()))
sys.path.append(str(Path("agency-agents").resolve()))

from orchestration.orchestrator import PipelineOrchestrator

async def run_benchmark():
    print("Initializing PipelineOrchestrator...")
    orchestrator = PipelineOrchestrator()
    
    # Pre-warm the domain agent so we don't count the initial load time
    domain_agent = orchestrator._get_domain_agent("roads")
    
    # Create a dummy 960x960 image mimicking the drone feed
    dummy_img = Image.fromarray(np.random.randint(0, 255, (960, 960, 3), dtype=np.uint8))
    img_byte_arr = io.BytesIO()
    dummy_img.save(img_byte_arr, format='JPEG')
    image_bytes = img_byte_arr.getvalue()
    
    num_iterations = 50
    
    times = {
        "ingestion": [],
        "enhancement": [],
        "inference_parallel": [],
        "total": []
    }
    
    print(f"Running {num_iterations} iterations for benchmark...")
    
    for i in range(num_iterations):
        t0_total = time.perf_counter()
        
        # 1. Ingestion
        t0 = time.perf_counter()
        original_image, metadata = orchestrator.ingestion.process_image(image_bytes)
        t1 = time.perf_counter()
        times["ingestion"].append((t1 - t0) * 1000)
        
        # 2. Enhancement
        t0 = time.perf_counter()
        enhanced_image = orchestrator.enhancer.enhance_image(original_image)
        t1 = time.perf_counter()
        times["enhancement"].append((t1 - t0) * 1000)
        
        # 3. Concurrent Inference (YOLO + MiDaS, includes MiDaS serialization)
        t0 = time.perf_counter()
        task_inference = asyncio.to_thread(domain_agent.analyze_image, enhanced_image)
        task_depth = asyncio.to_thread(orchestrator.depth_agent.estimate_depth, enhanced_image)
        inference_result, depth_map_b64 = await asyncio.gather(task_inference, task_depth)
        t1 = time.perf_counter()
        times["inference_parallel"].append((t1 - t0) * 1000)
        
        t1_total = time.perf_counter()
        times["total"].append((t1_total - t0_total) * 1000)
        
    print("\n--- BENCHMARK RESULTS (Average over 50 runs) ---")
    print(f"1. Image Ingestion & EXIF Parsing: {np.mean(times['ingestion']):.2f} ms")
    print(f"2. CLAHE Lightness Preprocessing: {np.mean(times['enhancement']):.2f} ms")
    print(f"3. Concurrent Parallel Execution (YOLO + MiDaS): {np.mean(times['inference_parallel']):.2f} ms")
    print(f"4. Total End-to-End Pipeline Latency: {np.mean(times['total']):.2f} ms")
    print("------------------------------------------------")
    
    if np.mean(times['total']) < 100:
        print("✅ SUCCESS: Pipeline meets sub-100ms real-time latency target.")
    else:
        print("❌ WARNING: Pipeline exceeds 100ms latency target.")

if __name__ == "__main__":
    asyncio.run(run_benchmark())
