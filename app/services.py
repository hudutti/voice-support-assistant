"""Pipeline steps. Each is async and swappable; stubs let the API run without ML deps."""
import asyncio

from app.stt import transcribe  # noqa: F401  (re-exported for the router)


_intent_model = None


async def classify_intent(text: str) -> str:
    global _intent_model
    if _intent_model is None:
        from app.intent import train

        _intent_model = await asyncio.to_thread(train)
    return str(_intent_model.predict([text])[0])


async def generate_reply(text: str, intent: str) -> str:
    from app.agent import run_agent

    return f"[{intent}] {await run_agent(text)}"
