# Neurivion Technologies — Multimodal Agentic AI for Essential Service Businesses

Production-ready Python project designed for field service industries (**Commercial Cleaning, Tree Removal, Waste Management, and Landscaping**).

## Core Modules
- **🎙️ Voice-to-Action (`src/voice/voice_transcriber.py`)**: Fast field speech transcription using `openai/whisper-large-v3-turbo` or Groq Whisper API, extracting structured job updates & customer follow-ups.
- **📸 Computer Vision Quoting (`src/vision/site_estimator.py`)**: Zero-shot object detection & segmentation (`IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-small`) + Vision-Language reasoning (`Qwen/Qwen2.5-VL-7B-Instruct` / Gemini 2.5 Flash) to estimate debris volume (cubic yards), tree diameter, square footage, and hazard complexity.
- **🧠 RAG-Powered Knowledge Base (`src/rag/company_knowledge.py`)**: Local vector store (`chromadb` + `BAAI/bge-small-en-v1.5`) grounded in company pricing sheets, SOPs, and municipal waste/tree regulations.
- **⚡ Autonomous Execution Agent (`src/agent/field_orchestrator.py`)**: LangGraph / tool-calling orchestrator that turns multimodal inputs into instant quotes, optimized crew schedules (OR-Tools / greedy routing), and Stripe/QuickBooks-ready invoices.
- **🌐 FastAPI Field Server (`src/api/main.py`)**: Unified REST endpoint for mobile tablets in the field (like the rugged field dashboard shown in your Neurivion Urban Greenworks showcase).

## Quickstart
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your free/cloud API keys (or run fully locally with Hugging Face models).
3. Index sample company SOPs & pricing:
   ```bash
   python src/rag/company_knowledge.py
   ```
4. Start the Field Operations API:
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```
# boring-task
