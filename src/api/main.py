"""
Neurivion Technologies — Field Operations Multimodal API
Powers rugged field tablets & mobile apps with Voice, Vision, RAG, and Autonomous Execution.
"""

import os
import tempfile
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form
from src.voice.voice_transcriber import FieldVoiceProcessor
from src.vision.site_estimator import ComputerVisionQuoter
from src.agent.field_orchestrator import AutonomousFieldAgent, optimize_crew_route

app = FastAPI(
    title="Neurivion Technologies — Boring Business AI Engine",
    version="1.0.0",
    description="Multimodal Agentic AI (Voice + Vision + RAG + Autonomous Execution) for Essential Services",
)

voice_engine = FieldVoiceProcessor()
vision_engine = ComputerVisionQuoter()
field_agent = AutonomousFieldAgent()


@app.get("/health")
def health_check():
    return {"status": "online", "platform": "Neurivion Field Ops AI"}


@app.post("/api/v1/field-job/process")
async def process_multimodal_job(
    customer_name: str = Form(...),
    text_note: str = Form(""),
    audio_file: Optional[UploadFile] = File(None),
    site_photo: Optional[UploadFile] = File(None),
):
    transcript = text_note
    if audio_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1]) as tmp_a:
            tmp_a.write(await audio_file.read())
            tmp_a_path = tmp_a.name
        try:
            spoken = voice_engine.transcribe_audio(tmp_a_path)
            transcript = f"{spoken} {text_note}".strip()
        finally:
            os.remove(tmp_a_path)

    vision_data = {}
    if site_photo is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(site_photo.filename)[1]) as tmp_i:
            tmp_i.write(await site_photo.read())
            tmp_i_path = tmp_i.name
        try:
            vision_data = vision_engine.analyze_site_photo(tmp_i_path, crew_notes=transcript)
        finally:
            os.remove(tmp_i_path)

    action_plan = field_agent.execute_field_workflow(
        customer_name=customer_name,
        voice_transcript=transcript,
        vision_assessment=vision_data,
    )

    return {
        "voice_transcript": transcript,
        "vision_assessment": vision_data,
        "autonomous_execution": action_plan,
    }


@app.post("/api/v1/dispatch/optimize-route")
def dispatch_route(stops: list[dict]):
    return {"optimized_route": optimize_crew_route(stops)}
