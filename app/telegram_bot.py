"""Telegram front end: voice notes and text in, answers out (text, plus a voice note if enabled).

Uses the Telegram Bot API over plain HTTPS with long polling, so it needs no public URL.
Setup: create a bot with @BotFather, then set TELEGRAM_BOT_TOKEN in your environment and run
`python -m app.telegram_bot`. The token is never logged or printed.
"""
import asyncio
import base64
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


class LocalPipeline:
    """Runs the models inside the bot process (development)."""

    async def _answer(self, question: str, want_audio: bool) -> dict:
        intent = await services.classify_intent(question)
        reply = (await services.generate_reply(question, intent)).split("] ", 1)[-1]
        audio = None
        if want_audio:
            try:
                from app import tts

                audio = await tts.synthesize(reply)
            except Exception:  # noqa: BLE001 - a missing voice reply is not fatal
                log.exception("text-to-speech failed")
        return {"intent": intent, "reply": reply, "reply_wav": audio}

    async def text(self, question: str, want_audio: bool) -> dict:
        return await self._answer(question, want_audio)

    async def voice(self, audio: bytes, want_audio: bool) -> dict:
        transcript = await services.transcribe(audio)
        if not transcript.strip():
            return {"transcript": ""}
        return {"transcript": transcript, **await self._answer(transcript, want_audio)}


class HttpPipeline:
    """Thin channel client: sends everything to the API service (production / Docker)."""

    def __init__(self, api_url: str, client: httpx.AsyncClient | None = None):
        self._url = api_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=300)

    @staticmethod
    def _unpack(body: dict) -> dict:
        wav = base64.b64decode(body["reply_audio_b64"]) if body.get("reply_audio_b64") else None
        return {"transcript": body.get("transcript"), "intent": body["intent"],
                "reply": body["reply"].split("] ", 1)[-1], "reply_wav": wav}

    async def text(self, question: str, want_audio: bool) -> dict:
        r = await self._client.post(f"{self._url}/v1/text", params={"audio_reply": want_audio}, json={"text": question})
        r.raise_for_status()
        return self._unpack(r.json())

    async def voice(self, audio: bytes, want_audio: bool) -> dict:
        r = await self._client.post(f"{self._url}/v1/voice", params={"audio_reply": want_audio},
                                    files={"file": ("voice.ogg", audio, "audio/ogg")})
        r.raise_for_status()
        body = r.json()
        if not body["transcript"].strip():
            return {"transcript": ""}
        return self._unpack(body)


class TelegramError(RuntimeError):
    """Telegram answered ok=false. The message holds Telegram's description only, never the URL or token."""

    def __init__(self, method: str, code: int | None, description: str):
        super().__init__(f"Telegram {method} failed ({code}): {description}")
        self.code = code


class TelegramBot:
    def __init__(self, token: str, client: httpx.AsyncClient | None = None, base_url: str = API, pipeline=None):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is not set")
        logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs request URLs, and Telegram URLs contain the token
        self._token = token
        self._base = base_url
        self._client = client or httpx.AsyncClient(timeout=70)
        self.pipeline = pipeline or (HttpPipeline(settings.api_url) if settings.api_url else LocalPipeline())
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

    async def send_voice(self, chat_id: int, wav: bytes) -> None:
        from app.audio.codec import wav_to_ogg_opus

        ogg = wav_to_ogg_opus(wav)
        await self._call("sendVoice", {"chat_id": chat_id}, files={"voice": ("reply.ogg", ogg, "audio/ogg")})

    async def deliver(self, chat_id: int, result: dict) -> None:
        await self.send_text(chat_id, result["reply"])
        if result.get("reply_wav"):
            try:
                await self.send_voice(chat_id, result["reply_wav"])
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
                    await self.deliver(chat_id, await self.pipeline.text(msg["text"], settings.telegram_voice_replies))
            elif msg.get("voice") or msg.get("audio"):
                media = msg.get("voice") or msg["audio"]
                if media.get("duration", 0) > MAX_VOICE_SECONDS or media.get("file_size", 0) > MAX_FILE_BYTES:
                    await self.send_text(chat_id, f"That message is too long. Please keep it under {MAX_VOICE_SECONDS} seconds.")
                    return
                result = await self.pipeline.voice(await self._download(media["file_id"]), settings.telegram_voice_replies)
                if not result["transcript"].strip():
                    await self.send_text(chat_id, "I couldn't hear anything in that message. Please try again.")
                    return
                await self.send_text(chat_id, f"I heard: \"{result['transcript']}\"")
                await self.deliver(chat_id, result)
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
