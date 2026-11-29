"""Tool-using support agent. Provider-agnostic: messages use the Anthropic block format.

LLM_PROVIDER=stub       deterministic planner, no API key (default, used by tests/CI)
LLM_PROVIDER=anthropic  real Claude tool use (needs ANTHROPIC_API_KEY, pip install anthropic)
LLM_PROVIDER=ollama     local model through Ollama (no cloud, pip install openai)
"""
import json
import re

from app.config import settings
from app.tools import TOOL_SPECS, run_tool

SYSTEM = (
    "You are a concise customer-support assistant. Use the tools to look up facts; "
    "answer only from tool results. If nothing relevant is found, say you will escalate to a human."
)
MAX_STEPS = 4
NOT_FOUND = ("Sorry, I don't have information on that. I can help with refunds, passwords, billing, "
             "delivery, subscriptions, support hours and order status.")


class StubLLM:
    """Rule-based stand-in so the agent loop is testable offline."""

    async def step(self, messages: list[dict]) -> list[dict]:
        last = messages[-1]
        if last["role"] == "user" and isinstance(last["content"], list):  # tool results came back
            result = "\n".join(b["content"] for b in last["content"] if b["type"] == "tool_result")
            if result.startswith("No FAQ entry found"):
                return [{"type": "text", "text": NOT_FOUND}]
            return [{"type": "text", "text": result}]
        text = last["content"]
        m = re.search(r"\b(\d{4,})\b", text)
        if m and "order" in text.lower():
            return [{"type": "tool_use", "id": "t1", "name": "check_order_status",
                     "input": {"order_id": m.group(1)}}]
        return [{"type": "tool_use", "id": "t1", "name": "search_faq", "input": {"query": text}}]


class AnthropicLLM:
    def __init__(self):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    async def step(self, messages: list[dict]) -> list[dict]:
        resp = await self.client.messages.create(
            model=settings.anthropic_model, max_tokens=512,
            system=SYSTEM, tools=TOOL_SPECS, messages=messages,
        )
        blocks = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return blocks


class OllamaLLM:
    """Local model via Ollama's OpenAI-compatible API. Converts the Anthropic block format both ways."""

    def __init__(self, client=None):
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(base_url=f"{settings.ollama_url}/v1", api_key="ollama", timeout=120)
        self.client = client

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": SYSTEM}]
        for m in messages:
            if isinstance(m["content"], str):
                out.append({"role": m["role"], "content": m["content"]})
            elif m["role"] == "assistant":
                text = " ".join(b["text"] for b in m["content"] if b["type"] == "text")
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                         for b in m["content"] if b["type"] == "tool_use"]
                msg = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:  # user turn carrying tool results
                out += [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                        for b in m["content"] if b["type"] == "tool_result"]
        return out

    async def step(self, messages: list[dict]) -> list[dict]:
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in TOOL_SPECS]
        resp = await self.client.chat.completions.create(
            model=settings.ollama_model, messages=self._messages(messages), tools=tools, max_tokens=300)
        msg = resp.choices[0].message
        blocks = [{"type": "text", "text": msg.content}] if msg.content else []
        for call in msg.tool_calls or []:
            blocks.append({"type": "tool_use", "id": call.id, "name": call.function.name,
                           "input": json.loads(call.function.arguments or "{}")})
        return blocks


def _llm():
    if settings.llm_provider == "anthropic":
        return AnthropicLLM()
    if settings.llm_provider == "ollama":
        return OllamaLLM()
    return StubLLM()


async def run_agent(user_text: str, llm=None) -> str:
    llm = llm or _llm()
    messages = [{"role": "user", "content": user_text}]
    for _ in range(MAX_STEPS):
        blocks = await llm.step(messages)
        calls = [b for b in blocks if b["type"] == "tool_use"]
        if not calls:
            return " ".join(b["text"] for b in blocks if b["type"] == "text").strip()
        messages.append({"role": "assistant", "content": blocks})
        results = [
            {"type": "tool_result", "tool_use_id": c["id"], "content": await run_tool(c["name"], c["input"])}
            for c in calls
        ]
        messages.append({"role": "user", "content": results})
    return "Sorry, I could not resolve this; escalating to a human agent."
