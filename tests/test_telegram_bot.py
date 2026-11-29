import asyncio
import urllib.parse
from pathlib import Path

import httpx
import pytest

from app import telegram_bot
from app.config import settings
from app.telegram_bot import TelegramBot

SAMPLE = (Path(__file__).resolve().parent.parent / "data" / "samples" / "refund.wav").read_bytes()
TOKEN = "123:TEST"


class FakeTelegram:
    """Stands in for api.telegram.org: records calls, serves one downloadable file."""

    def __init__(self, fail_method: str | None = None):
        self.calls: list[tuple[str, dict, bytes]] = []
        self.fail_method = fail_method

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith(f"/file/bot{TOKEN}/"):
            return httpx.Response(200, content=SAMPLE)
        method = path.rsplit("/", 1)[-1]
        body = request.content
        form = dict(urllib.parse.parse_qsl(body.decode(errors="ignore"))) if b"multipart" not in request.headers.get("content-type", "").encode() else {}
        self.calls.append((method, form, body))
        if method == self.fail_method:
            return httpx.Response(400, json={"ok": False, "description": "boom"})
        result = {"file_path": "voice/x.oga"} if method == "getFile" else {}
        return httpx.Response(200, json={"ok": True, "result": result})

    def sent(self, method: str):
        return [(f, b) for m, f, b in self.calls if m == method]


def make_bot(fake: FakeTelegram) -> TelegramBot:
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return TelegramBot(TOKEN, client=client, base_url="https://tg.test")


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(settings, "telegram_voice_replies", False)
    monkeypatch.setattr(settings, "telegram_allowed_chats", "")


def run(coro):
    return asyncio.run(coro)


def text_update(text, chat=1):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text}}


def test_requires_token():
    with pytest.raises(ValueError):
        TelegramBot("")


def test_start_sends_welcome():
    fake = FakeTelegram()
    run(make_bot(fake).handle_update(text_update("/start")))
    assert "voice message" in fake.sent("sendMessage")[0][0]["text"]


def test_text_question_gets_answer():
    fake = FakeTelegram()
    run(make_bot(fake).handle_update(text_update("how long do refunds take")))
    assert "5-7 business days" in fake.sent("sendMessage")[0][0]["text"]


def test_voice_message_is_transcribed_and_answered():
    fake = FakeTelegram()
    update = {"update_id": 2, "message": {"chat": {"id": 1}, "voice": {"file_id": "F1", "duration": 3, "file_size": 1000}}}
    run(make_bot(fake).handle_update(update))
    texts = [f["text"] for f, _ in fake.sent("sendMessage")]
    assert texts[0].startswith("I heard:") and "refund" in texts[0]
    assert "5-7 business days" in texts[1]
    assert fake.sent("getFile")[0][0]["file_id"] == "F1"


def test_voice_reply_is_sent_as_ogg_when_enabled(monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(settings, "telegram_voice_replies", True)
    fake = FakeTelegram()
    run(make_bot(fake).handle_update(text_update("how long do refunds take")))
    _, body = fake.sent("sendVoice")[0]
    assert b"OggS" in body and b'name="voice"' in body


def test_voice_reply_failure_does_not_lose_text_answer(monkeypatch):
    monkeypatch.setattr(settings, "telegram_voice_replies", True)
    fake = FakeTelegram(fail_method="sendVoice")
    run(make_bot(fake).handle_update(text_update("how long do refunds take")))
    assert len(fake.sent("sendMessage")) == 1


def test_too_long_voice_is_rejected_without_download():
    fake = FakeTelegram()
    update = {"update_id": 3, "message": {"chat": {"id": 1}, "voice": {"file_id": "F", "duration": 600, "file_size": 10}}}
    run(make_bot(fake).handle_update(update))
    assert "too long" in fake.sent("sendMessage")[0][0]["text"]
    assert not fake.sent("getFile")


def test_allow_list_ignores_other_chats(monkeypatch):
    monkeypatch.setattr(settings, "telegram_allowed_chats", "42")
    fake = FakeTelegram()
    bot = make_bot(fake)
    run(bot.handle_update(text_update("hello", chat=7)))
    assert not fake.calls
    run(bot.handle_update(text_update("/start", chat=42)))
    assert fake.sent("sendMessage")


def test_pipeline_error_gives_friendly_message(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(telegram_bot.services, "classify_intent", boom)
    fake = FakeTelegram()
    run(make_bot(fake).handle_update(text_update("hello")))
    assert fake.sent("sendMessage")[0][0]["text"] == telegram_bot.BUSY


def test_token_is_not_in_log_messages(caplog):
    fake = FakeTelegram(fail_method="getUpdates")
    bot = make_bot(fake)

    async def one_poll():
        task = asyncio.create_task(bot.run())
        await asyncio.sleep(0.2)
        task.cancel()

    caplog.set_level("DEBUG")
    run(one_poll())
    assert TOKEN not in caplog.text


def test_whisper_reads_telegram_ogg_voice_note():
    """Telegram sends OGG/Opus; check the real Whisper path can decode that format."""
    pytest.importorskip("faster_whisper")
    from app.audio.codec import wav_to_ogg_opus
    from app import stt

    monkey_provider = settings.stt_provider
    settings.stt_provider = "whisper"
    try:
        ogg = wav_to_ogg_opus(SAMPLE)
        assert ogg[:4] == b"OggS"
        assert "refund" in run(stt.transcribe(ogg)).lower()
    finally:
        settings.stt_provider = monkey_provider


def _poll_once(status_code, description):
    def handler(request):
        return httpx.Response(status_code, json={"ok": False, "error_code": status_code, "description": description})

    bot = TelegramBot(TOKEN, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), base_url="https://tg.test")
    return run(asyncio.wait_for(bot.run(), 2))


@pytest.mark.parametrize("code,desc", [(401, "Unauthorized"), (409, "Conflict: terminated by other getUpdates request")])
def test_fatal_telegram_errors_stop_the_bot_with_clear_message(code, desc, caplog):
    with pytest.raises(SystemExit):
        _poll_once(code, desc)
    assert TOKEN not in caplog.text
    assert ("rejected the bot token" in caplog.text) or ("already running" in caplog.text)
