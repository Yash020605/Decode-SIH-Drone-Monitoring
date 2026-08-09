from typing import Dict, Any
from pathlib import Path
import sys

# Setup paths for importing agents
sys.path.append(str(Path(__file__).parent.parent.resolve()))
from orchestration.ingestion_agent import IngestionAgent
from orchestration.enhancer_agent import EnhancerAgent

class PipelineOrchestrator:
    """
    The upstream state graph that coordinates image ingestion,
    preprocessing enhancement, and domain-specific inference.
    """

    def __init__(self):
        import torch
        self._log_vram("Before initializing Orchestrator")
        
        self.ingestion = IngestionAgent()
        self.enhancer = EnhancerAgent()
        self._agents = {}
        
        # Hardware Acceleration Provider Logic for ONNX
        self.ort_providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
        
        # Load the DepthAgent
        from orchestration.depth_agent import DepthAgent
        depth_onnx = Path("agency-agents/orchestration/models/midas_v21_small_256.onnx").resolve()
        depth_engine = Path("agency-agents/orchestration/models/midas_v21_small_256.engine").resolve()
        
        # If engine exists and TensorRT is requested, we can still load ONNX using TRT Provider, 
        # or load the TRT engine depending on ORT capabilities. Usually passing ONNX with TRT Provider is best.
        # But we will check if the user specifically generated .engine and TRT provider is enabled.
        if depth_engine.exists():
            print("TensorRT .engine found for MiDaS! Prioritizing TensorRT acceleration.")
            
        self.depth_agent = DepthAgent(str(depth_onnx), providers=self.ort_providers)
        self._log_vram("After initializing DepthAgent")

    def _log_vram(self, stage: str):
        """Helper to audit GPU memory to ensure safety under 6GB VRAM constraint."""
        try:
            import torch
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024**2)
                reserved = torch.cuda.memory_reserved() / (1024**2)
                print(f"[VRAM AUDIT] {stage}: Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")
        except ImportError:
            pass

    def _get_domain_agent(self, domain: str):
        """
        Dynamically lazy-loads the correct domain agent based on the target.
        """
        if domain == "roads":
            if "roads" not in self._agents:
                from agents.roads_agent.agent import RoadsAgent
                model_onnx = Path("agency-agents/agents/roads_agent/models/roads_v2.onnx").resolve()
                model_engine = Path("agency-agents/agents/roads_agent/models/roads_v2.engine").resolve()
                
                # Use .engine for YOLO if it exists, otherwise fallback to ONNX
                if model_engine.exists():
                    print("TensorRT .engine found for YOLO! Using TRT backend.")
                    model_path = str(model_engine)
                else:
                    model_path = str(model_onnx)
                    
                self._agents["roads"] = RoadsAgent(model_path)
                self._log_vram("After initializing RoadsAgent (YOLO)")
            return self._agents["roads"]
        elif domain == "infrastructure":
            if "infrastructure" not in self._agents:
                import sys
                # Add domain_agents path if not available
                domain_agents_path = str(Path(__file__).parent.parent / "domain_agents")
                if domain_agents_path not in sys.path:
                    sys.path.append(domain_agents_path)
                from infrastructure_agent import InfrastructureAgent
                self._agents["infrastructure"] = InfrastructureAgent()
                self._log_vram("After initializing InfrastructureAgent (ONNX)")
            return self._agents["infrastructure"]
        elif domain == "rail":
            if "rail" not in self._agents:
                import sys
                domain_agents_path = str(Path(__file__).parent.parent / "domain_agents")
                if domain_agents_path not in sys.path:
                    sys.path.append(domain_agents_path)
                from rail_agent import RailAgent
                self._agents["rail"] = RailAgent()
                self._log_vram("After initializing RailAgent (Mock)")
            return self._agents["rail"]
        else:
            raise ValueError(f"Unknown domain target: {domain}")

    async def process_payload_async(self, image_bytes: bytes, domain_target: str = "roads") -> Dict[str, Any]:
        """
        Executes the full pipeline on an incoming payload concurrently.
        """
        import asyncio
        
        # 1. Ingestion & Metadata Extraction
        original_image, metadata = self.ingestion.process_image(image_bytes)
        
        # 2. Dynamic Image Enhancement
        enhanced_image = self.enhancer.enhance_image(original_image)
        
        # 3. Domain Dispatch & 4. Concurrent Inference Execution
        task_depth = asyncio.to_thread(self.depth_agent.estimate_depth, enhanced_image)
        
        if domain_target == "all":
            # Run all 3 agents concurrently
            roads_agent = self._get_domain_agent("roads")
            infra_agent = self._get_domain_agent("infrastructure")
            rail_agent = self._get_domain_agent("rail")
            
            task_roads = asyncio.to_thread(roads_agent.analyze_image, enhanced_image)
            task_infra = asyncio.to_thread(infra_agent.analyze_image, enhanced_image)
            task_rail = asyncio.to_thread(rail_agent.analyze_image, enhanced_image)
            
            roads_res, infra_res, rail_res, depth_map_b64 = await asyncio.gather(
                task_roads, task_infra, task_rail, task_depth
            )
            
            # Merge results and tag with domain
            detections_list = []
            
            def extract_dets(res, dom_name):
                dets = res.get("detections", []) if isinstance(res, dict) else res
                for d in dets:
                    d["domain"] = dom_name
                return dets

            detections_list.extend(extract_dets(roads_res, "roads"))
            detections_list.extend(extract_dets(infra_res, "infrastructure"))
            detections_list.extend(extract_dets(rail_res, "rail"))
            
        else:
            # Single domain dispatch
            domain_agent = self._get_domain_agent(domain_target)
            task_inference = asyncio.to_thread(domain_agent.analyze_image, enhanced_image)
            
            inference_result, depth_map_b64 = await asyncio.gather(task_inference, task_depth)
            detections_list = inference_result.get("detections", []) if isinstance(inference_result, dict) else inference_result
            
            # Tag with the specific domain
            for d in detections_list:
                d["domain"] = domain_target
                
        from orchestration.severity import calculate_severity
        
        for idx, det in enumerate(detections_list):
            # Inject a mock depth defect value for the algorithm based on confidence
            det["mean_depth"] = min(1.0, det.get("confidence", 0.5) * 1.2)
            det["image_size"] = metadata.get("size", {"width": 960, "height": 960})
            
            sev = calculate_severity(det)
            det["severity_score"] = sev["score"]
            det["urgency_level"] = sev["urgency"]
        
        # 5. Aggregate Response
        response = {
            "metadata": metadata,
            "inference": {"detections": detections_list},
            "volumetric_depth_map": depth_map_b64
        }
        
        return response
