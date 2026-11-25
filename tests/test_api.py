from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_voice_ok():
    r = client.post("/v1/voice", files={"file": ("a.wav", b"fake-audio", "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "billing"
    assert "Refunds" in body["reply"]


def test_voice_empty_rejected():
    r = client.post("/v1/voice", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400
