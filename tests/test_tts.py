import asyncio

import pytest
from fastapi.testclient import TestClient

from app import tts
from app.config import settings
from app.main import app

client = TestClient(app)


def test_speak_stub_returns_wav():
    r = client.post("/v1/speak", json={"text": "hello"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"


def test_speak_rejects_empty_text():
    assert client.post("/v1/speak", json={"text": ""}).status_code == 422


def test_tts_to_stt_round_trip(monkeypatch):
    """Real models: speak a sentence with the HF TTS model, transcribe it with Whisper."""
    pytest.importorskip("transformers")
    pytest.importorskip("faster_whisper")
    from app import stt

    monkeypatch.setattr(settings, "tts_provider", "hf")
    monkeypatch.setattr(settings, "stt_provider", "whisper")
    wav = asyncio.run(tts.synthesize("please change my billing address"))
    text = asyncio.run(stt.transcribe(wav)).lower()
    assert "billing" in text and "address" in text
