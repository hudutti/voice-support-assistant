"""LLM agent with tool use. The model may call `search_faq` (RAG) before answering.

Providers: stub (no network), anthropic, openai. Any provider failure falls back to the stub.
"""
import asyncio
import json
import logging

from app.config import settings
from app.rag import search_faq_sync

log = logging.getLogger(__name__)

MAX_STEPS = 4
SYSTEM = (
    "You are a customer support voice assistant. The user's message is a speech transcript "
    "and may contain recognition errors. Use the search_faq tool to look up facts, answer only "
    "from what it returns, and keep the reply to one or two short sentences suitable for speech. "
    "If the FAQ has no answer, say you will escalate to a human agent."
)
TOOL_DESC = "Search the support FAQ for information relevant to the customer's question."


async def run_tool(name: str, args: dict) -> str:
    if name == "search_faq":
        return await asyncio.to_thread(search_faq_sync, str(args.get("query", "")))
    return f"Unknown tool: {name}"


async def stub_reply(text: str, intent: str) -> str:
    return f"[{intent}] {await run_tool('search_faq', {'query': text})}"


async def anthropic_reply(text: str, intent: str, client=None) -> str:
    if client is None:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    tools = [{
        "name": "search_faq",
        "description": TOOL_DESC,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }]
    messages = [{"role": "user", "content": f"(intent: {intent}) {text}"}]
    for _ in range(MAX_STEPS):
        resp = await client.messages.create(
            model=settings.anthropic_model, max_tokens=300,
            system=SYSTEM, tools=tools, messages=messages,
        )
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text").strip()
        messages.append({"role": "assistant", "content": resp.content})
        results = [
            {"type": "tool_result", "tool_use_id": b.id, "content": await run_tool(b.name, b.input)}
            for b in resp.content if b.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})
    raise RuntimeError("agent exceeded MAX_STEPS")


async def openai_reply(text: str, intent: str, client=None) -> str:
    if client is None:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
    tools = [{
        "type": "function",
        "function": {
            "name": "search_faq",
            "description": TOOL_DESC,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"(intent: {intent}) {text}"},
    ]
    for _ in range(MAX_STEPS):
        resp = await client.chat.completions.create(
            model=settings.openai_model, messages=messages, tools=tools, max_tokens=300,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return (msg.content or "").strip()
        messages.append(msg)
        for call in msg.tool_calls:
            out = await run_tool(call.function.name, json.loads(call.function.arguments or "{}"))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
    raise RuntimeError("agent exceeded MAX_STEPS")


PROVIDERS = {"anthropic": anthropic_reply, "openai": openai_reply}


async def generate_reply(text: str, intent: str) -> str:
    provider = PROVIDERS.get(settings.llm_provider)
    if provider is None:
        return await stub_reply(text, intent)
    try:
        return await provider(text, intent)
    except Exception:
        log.exception("LLM provider %s failed; falling back to stub", settings.llm_provider)
        return await stub_reply(text, intent)
