import asyncio

import httpx

from app.channels.telegram import TelegramBot


def make_bot(sent):
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/getFile"):
            return httpx.Response(200, json={"result": {"file_path": "voice/a.oga"}})
        if "/file/bot" in path:
            return httpx.Response(200, content=b"audio-bytes")
        if path.endswith("/sendMessage"):
            sent.append(req.read().decode())
            return httpx.Response(200, json={"ok": True})
        if path.endswith("/getUpdates"):
            return httpx.Response(200, json={"result": [
                {"update_id": 7, "message": {"chat": {"id": 1}, "voice": {"file_id": "f"}}}]})
        return httpx.Response(404)

    return TelegramBot("TOKEN", httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_voice_message_goes_through_pipeline():
    sent = []
    bot = make_bot(sent)
    assert asyncio.run(bot.poll_once()) == 1
    assert bot.offset == 8
    assert "refund" in sent[0].lower() and '"chat_id":1' in sent[0].replace(" ", "")


def test_text_and_commands():
    bot = make_bot([])
    assert "voice message" in asyncio.run(bot.reply_to({"text": "/start"}))
    assert "5-7 business days" in asyncio.run(bot.reply_to({"text": "I want a refund"}))
    assert "only handle" in asyncio.run(bot.reply_to({"photo": []}))


def test_requires_token():
    try:
        TelegramBot("")
    except ValueError:
        return
    raise AssertionError
