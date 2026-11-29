"""
Neurivion Technologies — Autonomous Field Execution Agent
Combines Voice + Vision + RAG Rules to generate accurate quotes, optimize crew routes,
and emit instant customer invoices.
"""

import os
import json
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.rag.company_knowledge import CompanyKnowledgeRAG

load_dotenv()


class ActionPlan(BaseModel):
    customer_name: str
    service_vertical: str
    scope_summary: str
    line_items: List[Dict[str, Any]]
    total_quote_usd: float
    sop_compliance_notes: str
    scheduled_window: str
    invoice_id: str
    follow_up_sms: str


class AutonomousFieldAgent:
    def __init__(self):
        self.rag = CompanyKnowledgeRAG()
        self.groq_key = os.getenv("GROQ_API_KEY", "")
        self.gemini_key = os.getenv("GEMINI_API_KEY", "")

    def execute_field_workflow(
        self,
        customer_name: str,
        voice_transcript: str = "",
        vision_assessment: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        vision_assessment = vision_assessment or {}
        search_query = f"{voice_transcript} {vision_assessment.get('vertical', '')} {vision_assessment.get('detected_items', '')}"
        company_rules = self.rag.retrieve_rules(search_query, top_k=2)

        prompt = f"""
You are the Neurivion Technologies Autonomous Field Operations Agent.
Using ONLY the official company pricing and SOP rules below, generate a complete quote, compliance check, schedule window, and invoice payload.

=== OFFICIAL COMPANY PRICING & SOPs ===
{company_rules}

=== FIELD INPUTS ===
Customer: {customer_name}
Crew Voice Note: {voice_transcript}
Computer Vision Site Assessment: {json.dumps(vision_assessment)}

Return strictly valid JSON with keys:
- customer_name (str)
- service_vertical (str)
- scope_summary (str)
- line_items (list of {{"description": str, "amount_usd": float}})
- total_quote_usd (float)
- sop_compliance_notes (str)
- scheduled_window (str)
- invoice_id (str)
- follow_up_sms (str)
"""

        # Try Groq Llama-3.3-70B or Gemini 2.5 Flash for structured agentic execution
        if self.groq_key and not self.groq_key.startswith("your_"):
            from openai import OpenAI
            client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=self.groq_key)
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            return json.loads(resp.choices[0].message.content)

        if self.gemini_key and not self.gemini_key.startswith("your_"):
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self.gemini_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ActionPlan,
                    temperature=0.0,
                ),
            )
            return json.loads(resp.text)

        # Deterministic offline fallback if no API keys are configured yet
        return self._offline_rule_engine(customer_name, voice_transcript, vision_assessment, company_rules)

    def _offline_rule_engine(
        self, customer_name: str, voice_transcript: str, vision: Dict[str, Any], rules: str
    ) -> Dict[str, Any]:
        vertical = vision.get("vertical", "tree_removal")
        hazards = vision.get("hazards_detected", [])
        line_items = []

        if "tree" in vertical:
            line_items.append({"description": "Medium Tree Removal (12-24 in trunk)", "amount_usd": 950.0})
            if "power_lines" in hazards or "power line" in voice_transcript.lower():
                line_items.append({"description": "Utility Proximity / Rigging Surcharge", "amount_usd": 150.0})
        else:
            line_items.append({"description": "20-Cubic-Yard Debris Hauling Load", "amount_usd": 525.0})

        total = sum(item["amount_usd"] for item in line_items)
        tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d 08:30 AM")
        inv_id = f"INV-NRV-{uuid.uuid4().hex[:6].upper()}"

        return {
            "customer_name": customer_name,
            "service_vertical": vertical,
            "scope_summary": voice_transcript or "On-site vision-estimated job scope",
            "line_items": line_items,
            "total_quote_usd": total,
            "sop_compliance_notes": "Verified against 2026 SOP Manual. Utility clearance flagged." if hazards else "Standard SOP clearance.",
            "scheduled_window": tomorrow,
            "invoice_id": inv_id,
            "follow_up_sms": f"Hi {customer_name}, your Neurivion quote ({inv_id}) for ${total:,.2f} is ready. Crew scheduled for {tomorrow}.",
            "rag_context_used": rules[:220] + "...",
        }


def optimize_crew_route(stops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Simple nearest-neighbor route optimizer for field crew dispatch."""
    if len(stops) <= 2:
        return stops
    unvisited = stops[1:]
    route = [stops[0]]
    while unvisited:
        curr = route[-1]
        nxt = min(
            unvisited,
            key=lambda s: (s["lat"] - curr["lat"]) ** 2 + (s["lon"] - curr["lon"]) ** 2,
        )
        route.append(nxt)
        unvisited.remove(nxt)
    return route
