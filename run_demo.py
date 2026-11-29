"""
End-to-End Local Demo for Neurivion Technologies Field Ops Agent
Run: python run_demo.py
"""

import json
from src.agent.field_orchestrator import AutonomousFieldAgent, optimize_crew_route

if __name__ == "__main__":
    agent = AutonomousFieldAgent()

    # Simulated multimodal output from a crew member on-site
    sample_voice = "Hey dispatch, we're at Oakridge Plaza. Medium fallen oak tree about 18 inches thick leaning near power lines."
    sample_vision = {
        "vertical": "tree_removal",
        "detected_items": ["fallen_oak_tree", "power_lines", "yard_debris"],
        "estimated_volume_or_area": "18-inch trunk diameter, ~12 cubic yards brush",
        "hazards_detected": ["power_lines"],
        "complexity_level": "high",
        "confidence": 0.94,
    }

    result = agent.execute_field_workflow(
        customer_name="Oakridge Commercial Plaza",
        voice_transcript=sample_voice,
        vision_assessment=sample_vision,
    )

    print("=== NEURIVION AUTONOMOUS FIELD EXECUTION OUTPUT ===")
    print(json.dumps(result, indent=2))
