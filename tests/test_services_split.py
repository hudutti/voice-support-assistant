import base64
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.telegram_bot import HttpPipeline, TelegramBot

from tests.test_telegram_bot import SAMPLE, TOKEN, FakeTelegram

client = TestClient(app)


def test_text_endpoint():
    r = client.post("/v1/text", json={"text": "how long do refunds take"})
    assert r.status_code == 200
    body = r.json()
    assert "5-7 business days" in body["reply"] and body["reply_audio_b64"] is None


def test_text_endpoint_audio_and_validation():
    body = client.post("/v1/text?audio_reply=true", json={"text": "refund"}).json()
    assert base64.b64decode(body["reply_audio_b64"])[:4] == b"RIFF"
    assert client.post("/v1/text", json={"text": ""}).status_code == 422


def test_readiness_goes_from_starting_to_ready():
    with TestClient(app) as c:
        for _ in range(100):
            r = c.get("/health/ready")
            if r.status_code == 200:
                break
            time.sleep(0.1)
        assert r.status_code == 200 and r.json() == {"status": "ready"}
        assert c.get("/health").json() == {"status": "ok"}


def test_readiness_reports_failed_warmup(monkeypatch):
    import app.main as main

    def boom():
        raise RuntimeError("chroma unreachable")

    monkeypatch.setattr(main, "_warm_up", boom)
    with TestClient(app) as c:
        for _ in range(100):
            r = c.get("/health/ready")
            if r.status_code == 503 and r.json()["status"] == "failed":
                break
            time.sleep(0.1)
        assert r.status_code == 503 and "chroma unreachable" in r.json()["error"]


def fake_api(request: httpx.Request) -> httpx.Response:
    voice = request.url.path == "/v1/voice"
    audio = base64.b64encode(SAMPLE).decode() if request.url.params.get("audio_reply") == "true" else None
    body = {"intent": "billing", "reply": "[billing] Refunds take 5-7 business days.", "reply_audio_b64": audio}
    if voice:
        body["transcript"] = "I want a refund"
    return httpx.Response(200, json=body)


def make_http_bot(fake_tg):
    tg = httpx.AsyncClient(transport=httpx.MockTransport(fake_tg))
    api = HttpPipeline("http://api:8000", client=httpx.AsyncClient(transport=httpx.MockTransport(fake_api)))
    return TelegramBot(TOKEN, client=tg, base_url="https://tg.test", pipeline=api)


def test_bot_via_api_voice_note(monkeypatch):
    import asyncio

    pytest.importorskip("av")
    monkeypatch.setattr(settings, "telegram_voice_replies", True)
    fake = FakeTelegram()
    update = {"update_id": 1, "message": {"chat": {"id": 1}, "voice": {"file_id": "F", "duration": 3, "file_size": 100}}}
    asyncio.run(make_http_bot(fake).handle_update(update))
    texts = [f["text"] for f, _ in fake.sent("sendMessage")]
    assert texts == ['I heard: "I want a refund"', "Refunds take 5-7 business days."]
    assert b"OggS" in fake.sent("sendVoice")[0][1]


def test_bot_via_api_text_without_voice(monkeypatch):
    import asyncio

    monkeypatch.setattr(settings, "telegram_voice_replies", False)
    fake = FakeTelegram()
    asyncio.run(make_http_bot(fake).handle_update({"update_id": 1, "message": {"chat": {"id": 1}, "text": "hi"}}))
    assert fake.sent("sendMessage")[0][0]["text"] == "Refunds take 5-7 business days."
    assert not fake.sent("sendVoice")


def test_bot_via_api_down_gives_friendly_error():
    import asyncio

    def down(request):
        return httpx.Response(503, json={})

    fake = FakeTelegram()
    tg = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    bot = TelegramBot(TOKEN, client=tg, base_url="https://tg.test",
                      pipeline=HttpPipeline("http://api:8000", client=httpx.AsyncClient(transport=httpx.MockTransport(down))))
    asyncio.run(bot.handle_update({"update_id": 1, "message": {"chat": {"id": 1}, "text": "hi"}}))
    assert "went wrong" in fake.sent("sendMessage")[0][0]["text"]
