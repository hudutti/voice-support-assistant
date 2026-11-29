"""Telegram front end: voice notes and text in, answers out (text, plus a voice note if enabled).

Uses the Telegram Bot API over plain HTTPS with long polling, so it needs no public URL.
Setup: create a bot with @BotFather, then set TELEGRAM_BOT_TOKEN in your environment and run
`python -m app.telegram_bot`. The token is never logged or printed.
"""
import asyncio
import logging
import sys

import httpx

from app import services
from app.config import settings

log = logging.getLogger("telegram_bot")
API = "https://api.telegram.org"
MAX_VOICE_SECONDS = 60
MAX_FILE_BYTES = 5 * 1024 * 1024
WELCOME = "Hi! Send me a voice message or a text question, for example: \"I want a refund for my order\"."
BUSY = "Sorry, something went wrong on my side. Please try again."


class TelegramError(RuntimeError):
    """Telegram answered ok=false. The message holds Telegram's description only, never the URL or token."""

    def __init__(self, method: str, code: int | None, description: str):
        super().__init__(f"Telegram {method} failed ({code}): {description}")
        self.code = code


class TelegramBot:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None, base_url: str = API):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is not set")
        logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs request URLs, and Telegram URLs contain the token
        self._token = token
        self._base = base_url
        self._client = client or httpx.AsyncClient(timeout=70)
        self.allowed = {c.strip() for c in settings.telegram_allowed_chats.split(",") if c.strip()}

    async def _call(self, method: str, data: dict | None = None, files: dict | None = None) -> dict:
        r = await self._client.post(f"{self._base}/bot{self._token}/{method}", data=data, files=files)
        try:
            body = r.json()
        except ValueError:
            raise TelegramError(method, r.status_code, "response was not JSON") from None
        if not body.get("ok"):
            raise TelegramError(method, body.get("error_code", r.status_code), body.get("description", "unknown error"))
        return body["result"]

    async def _download(self, file_id: str) -> bytes:
        info = await self._call("getFile", {"file_id": file_id})
        r = await self._client.get(f"{self._base}/file/bot{self._token}/{info['file_path']}")
        if r.status_code != 200:  # raise_for_status() would put the token-bearing URL in the message
            raise RuntimeError(f"file download failed with HTTP {r.status_code}")
        return r.content

    async def send_text(self, chat_id: int, text: str) -> None:
        await self._call("sendMessage", {"chat_id": chat_id, "text": text})

    async def send_voice(self, chat_id: int, text: str) -> None:
        from app import tts
        from app.audio.codec import wav_to_ogg_opus

        ogg = wav_to_ogg_opus(await tts.synthesize(text))
        await self._call("sendVoice", {"chat_id": chat_id}, files={"voice": ("reply.ogg", ogg, "audio/ogg")})

    async def answer(self, chat_id: int, question: str) -> None:
        intent = await services.classify_intent(question)
        reply = (await services.generate_reply(question, intent)).split("] ", 1)[-1]
        await self.send_text(chat_id, reply)
        if settings.telegram_voice_replies:
            try:
                await self.send_voice(chat_id, reply)
            except Exception:  # the text answer was already sent; a missing voice note is not fatal
                log.exception("voice reply failed")

    async def handle_update(self, update: dict) -> None:
        msg = update.get("message") or {}
        chat_id = (msg.get("chat") or {}).get("id")
        if chat_id is None:
            return
        if self.allowed and str(chat_id) not in self.allowed:
            log.warning("ignored message from chat %s (not in allow-list)", chat_id)
            return
        try:
            if msg.get("text"):
                if msg["text"].startswith("/start"):
                    await self.send_text(chat_id, WELCOME)
                else:
                    await self.answer(chat_id, msg["text"])
            elif msg.get("voice") or msg.get("audio"):
                media = msg.get("voice") or msg["audio"]
                if media.get("duration", 0) > MAX_VOICE_SECONDS or media.get("file_size", 0) > MAX_FILE_BYTES:
                    await self.send_text(chat_id, f"That message is too long. Please keep it under {MAX_VOICE_SECONDS} seconds.")
                    return
                transcript = await services.transcribe(await self._download(media["file_id"]))
                if not transcript.strip():
                    await self.send_text(chat_id, "I couldn't hear anything in that message. Please try again.")
                    return
                await self.send_text(chat_id, f"I heard: \"{transcript}\"")
                await self.answer(chat_id, transcript)
            else:
                await self.send_text(chat_id, WELCOME)
        except Exception:
            log.exception("failed to handle update")
            try:
                await self.send_text(chat_id, BUSY)
            except Exception:
                log.exception("could not send error message")

    async def run(self) -> None:
        offset = 0
        log.info("bot started; waiting for messages")
        while True:
            try:
                updates = await self._call("getUpdates", {"offset": offset, "timeout": 30})
            except TelegramError as exc:
                if exc.code in (401, 404):
                    log.error("Telegram rejected the bot token (%s). Check that TELEGRAM_BOT_TOKEN is exactly the "
                              "token from @BotFather: no angle brackets, no spaces.", exc.code)
                    raise SystemExit(1) from None
                if exc.code == 409:
                    log.error("Another copy of this bot is already running (409). Close the other window first.")
                    raise SystemExit(1) from None
                log.warning("%s", exc)
                await asyncio.sleep(5)
                continue
            except Exception as exc:
                log.warning("polling error: %s", type(exc).__name__)  # never log the URL: it contains the token
                await asyncio.sleep(5)
                continue
            for update in updates:
                offset = update["update_id"] + 1
                await self.handle_update(update)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        bot = TelegramBot(settings.telegram_bot_token)
    except ValueError as exc:
        sys.exit(str(exc))
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
