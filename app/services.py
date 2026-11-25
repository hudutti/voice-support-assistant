"""Pipeline steps. Each is async and swappable; stubs let the API run without ML deps."""
import asyncio

FAQ = {
    "refund": "Refunds are processed within 5-7 business days.",
    "password": "Use 'Forgot password' on the login page to reset it.",
}


from app.stt import transcribe  # noqa: F401  (re-exported for the router)


_intent_model = None


async def classify_intent(text: str) -> str:
    global _intent_model
    if _intent_model is None:
        from app.intent import train

        _intent_model = await asyncio.to_thread(train)
    return str(_intent_model.predict([text])[0])


async def search_faq(query: str) -> str:
    for key, answer in FAQ.items():
        if key in query.lower():
            return answer
    return "No FAQ entry found."


async def generate_reply(text: str, intent: str) -> str:
    # TODO: LLM agent with tool use (search_faq) + RAG
    context = await search_faq(text)
    return f"[{intent}] {context}"
