import asyncio
from pathlib import Path

import pytest

from app import stt
from app.config import settings

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "samples" / "refund.wav"


def test_whisper_transcribes_sample(monkeypatch):
    pytest.importorskip("faster_whisper")
    monkeypatch.setattr(settings, "stt_provider", "whisper")
    text = asyncio.run(stt.transcribe(SAMPLE.read_bytes())).lower()
    assert "refund" in text
