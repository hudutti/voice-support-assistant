import asyncio
import base64

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)
FILE = {"file": ("a.wav", b"fake-audio", "audio/wav")}


def test_no_audio_by_default():
    assert client.post("/v1/voice", files=FILE).json()["reply_audio_b64"] is None


def test_audio_reply_is_base64_wav():
    body = client.post("/v1/voice?audio_reply=true", files=FILE).json()
    assert base64.b64decode(body["reply_audio_b64"])[:4] == b"RIFF"


def test_full_stack_real_models(monkeypatch, tmp_path):
    """Whisper + Chroma + HF text-to-speech together; the spoken reply is transcribed back."""
    pytest.importorskip("chromadb")
    pytest.importorskip("transformers")
    pytest.importorskip("faster_whisper")
    from pathlib import Path

    from app import stt, tts, vectorstore

    monkeypatch.setattr(settings, "stt_provider", "whisper")
    monkeypatch.setattr(settings, "tts_provider", "hf")
    monkeypatch.setattr(settings, "rag_backend", "chroma")
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    vectorstore._collection.cache_clear()
    sample = Path(__file__).resolve().parent.parent / "data" / "samples" / "wer" / "s1.wav"  # "I want a refund..."
    r = client.post("/v1/voice?audio_reply=true", files={"file": ("s1.wav", sample.read_bytes(), "audio/wav")})
    body = r.json()
    assert r.status_code == 200 and body["intent"] == "billing" and "5-7" in body["reply"]
    spoken_back = asyncio.run(stt.transcribe(base64.b64decode(body["reply_audio_b64"]))).lower()
    # Whisper tiny is not perfect on synthetic speech: require at least 2 of the key words to survive the round trip
    assert sum(w in spoken_back for w in ("refund", "processed", "business", "days", "approved")) >= 2, spoken_back
    vectorstore._collection.cache_clear()
