import json
import sys
from pathlib import Path

# Add agency-agents directory to path to allow importing RoadsAgent
sys.path.append(str(Path("agency-agents").resolve()))

from agents.roads_agent.agent import RoadsAgent

def main():
    agent = RoadsAgent()
    
    # We will test using an image from the raw dataset
    test_image_path = list(Path("data/raw/road_damage/data/images").glob("*.jpg"))[0]
    
    print(f"Testing inference on {test_image_path}...")
    result = agent.analyze_image(str(test_image_path))
    
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
