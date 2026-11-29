"""
Neurivion Technologies — Voice-to-Action Field Module
Transcribes noisy on-site crew voice memos into structured operational intents.
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv

load_dotenv()


class FieldVoiceProcessor:
    def __init__(self):
        self.groq_key = os.getenv("GROQ_API_KEY", "")
        self.local_model_id = os.getenv("WHISPER_MODEL", "openai/whisper-large-v3-turbo")
        self._local_pipe = None

    def transcribe_audio(self, audio_path: str) -> str:
        """Uses ultra-fast Groq Whisper API if configured, otherwise falls back to local Hugging Face Whisper."""
        if self.groq_key and not self.groq_key.startswith("your_"):
            from groq import Groq
            client = Groq(api_key=self.groq_key)
            with open(audio_path, "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=(os.path.basename(audio_path), audio_file.read()),
                    model="whisper-large-v3-turbo",
                    response_format="text",
                )
            return str(transcription).strip()

        # Local fallback using Hugging Face Transformers
        if self._local_pipe is None:
            import torch
            from transformers import pipeline
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._local_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.local_model_id,
                device=device,
            )
        result = self._local_pipe(audio_path)
        return result["text"].strip()


if __name__ == "__main__":
    print("FieldVoiceProcessor ready. Supports Groq Whisper-Large-v3-Turbo & local Hugging Face fallback.")
