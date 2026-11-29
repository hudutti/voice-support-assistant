"""Telegram channel: long-polls the Bot API and runs each message through the same pipeline as /v1/voice.

Voice/audio message -> STT -> intent -> agent reply. Plain text skips STT.
Run:  python -m app.channels.telegram   (needs TELEGRAM_BOT_TOKEN in .env)
"""
import asyncio
import logging

import httpx

from app import services
from app.config import settings

log = logging.getLogger("telegram")
API = "https://api.telegram.org"
HELP = "Send me a voice message or text with your question and I will answer from our FAQ."


class TelegramBot:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is not set")
        self.base = f"{API}/bot{token}"
        self.file_base = f"{API}/file/bot{token}"
        self.client = client or httpx.AsyncClient(timeout=70)
        self.offset = 0

    async def _call(self, method: str, **params) -> dict:
        r = await self.client.post(f"{self.base}/{method}", json=params)
        r.raise_for_status()
        return r.json()

    async def _download(self, file_id: str) -> bytes:
        info = await self._call("getFile", file_id=file_id)
        r = await self.client.get(f"{self.file_base}/{info['result']['file_path']}")
        r.raise_for_status()
        return r.content

    async def reply_to(self, message: dict) -> str | None:
        """Pipeline for one Telegram message; returns the reply text (None = ignore)."""
        text = message.get("text")
        if text:
            if text.startswith("/"):
                return HELP
            transcript = text
        else:
            media = message.get("voice") or message.get("audio")
            if not media:
                return "I can only handle voice messages and text. " + HELP
            transcript = await services.transcribe(await self._download(media["file_id"]))
            if not transcript:
                return "I could not hear anything in that message, please try again."
        intent = await services.classify_intent(transcript)
        reply = await services.generate_reply(transcript, intent)
        return f'You said: "{transcript}"\n\n{reply}' if not text else reply

    async def handle_update(self, update: dict) -> None:
        message = update.get("message")
        if not message:
            return
        try:
            reply = await self.reply_to(message)
        except Exception:  # keep the polling loop alive on a bad message
            log.exception("failed to handle update %s", update.get("update_id"))
            reply = "Sorry, something went wrong on my side."
        if reply:
            await self._call("sendMessage", chat_id=message["chat"]["id"], text=reply)

    async def poll_once(self) -> int:
        data = await self._call("getUpdates", offset=self.offset, timeout=50)
        updates = data.get("result", [])
        for u in updates:
            self.offset = u["update_id"] + 1
            await self.handle_update(u)
        return len(updates)

    async def run(self) -> None:
        log.info("telegram bot polling")
        while True:
            try:
                await self.poll_once()
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (401, 404):  # bad/revoked token: retrying cannot help
                    raise SystemExit("Telegram rejected the bot token (401). Check TELEGRAM_BOT_TOKEN in .env.") from None
                log.exception("telegram poll failed, retrying")
                await asyncio.sleep(5)
            except httpx.HTTPError:
                log.exception("telegram poll failed, retrying")
                await asyncio.sleep(5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not settings.telegram_bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is empty. Get a token from @BotFather and set it in .env, e.g. TELEGRAM_BOT_TOKEN=123456:ABC...")
    asyncio.run(TelegramBot(settings.telegram_bot_token).run())
