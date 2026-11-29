import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from app.config import settings
from app.routers import v1

log = logging.getLogger("app")


def _warm_up() -> None:
    """Load the heavy models once at startup so the first real request is fast."""
    from app import services

    if settings.stt_provider == "whisper":
        from app import stt

        stt._model()
    if settings.tts_provider == "hf":
        from app import tts

        tts._model()
    if settings.rag_backend == "chroma":
        from app import vectorstore

        vectorstore._collection()
    from app.intent import train

    services._intent_model = train()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.warmup_error = None

    async def warm():
        try:
            await asyncio.to_thread(_warm_up)
            app.state.ready = True
            log.info("warm-up finished; service is ready")
        except Exception as exc:  # noqa: BLE001
            app.state.warmup_error = f"{type(exc).__name__}: {exc}"
            log.exception("warm-up failed")

    task = asyncio.create_task(warm())
    yield
    task.cancel()


app = FastAPI(title="Voice Support Assistant", version="0.1.0", lifespan=lifespan)
app.include_router(v1.router)


@app.get("/health")
async def health() -> dict:
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(response: Response) -> dict:
    """Readiness: models are loaded and dependencies (e.g. Chroma) are reachable."""
    if app.state.warmup_error:
        response.status_code = 503
        return {"status": "failed", "error": app.state.warmup_error}
    if not app.state.ready:
        response.status_code = 503
        return {"status": "starting"}
    return {"status": "ready"}
