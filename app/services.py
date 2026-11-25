"""Pipeline steps. Each is async and swappable; stubs let the API run without ML deps."""
import asyncio

FAQ = {
    "refund": "Refunds are processed within 5-7 business days.",
    "password": "Use 'Forgot password' on the login page to reset it.",
}


async def transcribe(audio: bytes) -> str:
    # TODO: replace with faster-whisper (run in a thread: asyncio.to_thread)
    await asyncio.sleep(0)
    return "I want a refund for my order"


async def classify_intent(text: str) -> str:
    # TODO: replace with scikit-learn / fine-tuned transformer
    t = text.lower()
    if "refund" in t or "invoice" in t:
        return "billing"
    if "password" in t or "error" in t:
        return "technical"
    return "other"


async def search_faq(query: str) -> str:
    for key, answer in FAQ.items():
        if key in query.lower():
            return answer
    return "No FAQ entry found."


async def generate_reply(text: str, intent: str) -> str:
    # TODO: LLM agent with tool use (search_faq) + RAG
    context = await search_faq(text)
    return f"[{intent}] {context}"
