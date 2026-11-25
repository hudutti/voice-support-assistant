"""Speech-to-text. Whisper runs in a worker thread so the event loop stays free."""
import asyncio
import os
import tempfile
from functools import lru_cache

from app.config import settings


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel  # heavy import, load lazily

    return WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")


def _transcribe_sync(audio: bytes) -> str:
    # faster-whisper reads from a path/file-like; keep the original bytes as-is
    with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
        f.write(audio)
        path = f.name
    try:
        segments, _info = _model().transcribe(path, beam_size=1, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        os.unlink(path)


async def transcribe(audio: bytes) -> str:
    if settings.stt_provider == "whisper":
        return await asyncio.to_thread(_transcribe_sync, audio)
    return "I want a refund for my order"  # stub
