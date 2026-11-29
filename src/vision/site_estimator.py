"""
Neurivion Technologies — Computer Vision Quoting & Site Estimator
Analyzes field photos of fallen trees, debris piles, or commercial spaces to estimate
material type, volume/dimensions, hazards, and job complexity.
"""

import os
import json
from typing import Dict, Any, List
from PIL import Image
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class SiteAssessment(BaseModel):
    vertical: str = Field(description="tree_removal, waste_management, commercial_cleaning, or landscaping")
    detected_items: List[str] = Field(description="Objects/materials identified in photo")
    estimated_volume_or_area: str = Field(description="e.g., '18 cubic yards', '20-inch diameter oak trunk', '3500 sq ft'")
    hazards_detected: List[str] = Field(description="e.g., 'power_lines', 'treated_lumber', 'steep_slope', or empty")
    complexity_level: str = Field(description="low, medium, or high")
    confidence: float = Field(ge=0.0, le=1.0)


class ComputerVisionQuoter:
    def __init__(self):
        self.gemini_key = os.getenv("GEMINI_API_KEY", "")
        self.detector_id = os.getenv("VISION_DETECTOR_MODEL", "IDEA-Research/grounding-dino-base")
        self._detector = None
        self._processor = None

    def analyze_site_photo(self, image_path: str, crew_notes: str = "") -> Dict[str, Any]:
        """
        Uses Gemini 2.5 Flash Vision (structured JSON output) when API key is present,
        or runs local GroundingDINO zero-shot object detection + heuristic volume estimation.
        """
        if self.gemini_key and not self.gemini_key.startswith("your_"):
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.gemini_key)
            img = Image.open(image_path)
            prompt = (
                "You are an expert field estimator for tree removal, waste hauling, landscaping, and commercial cleaning. "
                f"Analyze this site image and crew notes ('{crew_notes}'). "
                "Identify materials, estimate volume/size/area, detect hazards (power lines, hazardous waste, structures), "
                "and rate job complexity."
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SiteAssessment,
                    temperature=0.1,
                ),
            )
            return json.loads(response.text)

        return self._local_grounding_dino_estimate(image_path)

    def _local_grounding_dino_estimate(self, image_path: str) -> Dict[str, Any]:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._detector is None:
            self._processor = AutoProcessor.from_pretrained(self.detector_id)
            self._detector = AutoModelForZeroShotObjectDetection.from_pretrained(self.detector_id).to(device)

        image = Image.open(image_path).convert("RGB")
        labels = "fallen tree. debris pile. dumpster. power line. commercial floor. overgrown grass."
        inputs = self._processor(images=image, text=labels, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = self._detector(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=0.30, text_threshold=0.25, target_sizes=[image.size[::-1]]
        )[0]

        detected = [str(lbl) for lbl in results["labels"]]
        img_area = image.size[0] * image.size[1]
        box_area_ratio = sum(
            ((b[2] - b[0]) * (b[3] - b[1])).item() for b in results["boxes"]
        ) / max(img_area, 1)

        est_yards = max(5, round(box_area_ratio * 35))
        hazards = ["power_lines"] if "power line" in detected else []

        return {
            "vertical": "tree_removal" if "fallen tree" in detected else "waste_management",
            "detected_items": list(set(detected)) or ["general_debris"],
            "estimated_volume_or_area": f"~{est_yards} cubic yards (bbox coverage {box_area_ratio:.0%})",
            "hazards_detected": hazards,
            "complexity_level": "high" if hazards or est_yards > 18 else "medium",
            "confidence": round(float(results["scores"].mean().item()), 3) if len(results["scores"]) > 0 else 0.65,
        }
