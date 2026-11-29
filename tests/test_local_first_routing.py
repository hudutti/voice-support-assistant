import asyncio
from types import SimpleNamespace as NS

from app import agent, services
from app.config import settings


class CountingLLM:
    def __init__(self):
        self.calls = 0

    async def step(self, messages):
        self.calls += 1
        return [{"type": "text", "text": "llm answer"}]


def _use_cloud_llm(monkeypatch, llm, routing="fallback"):
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_routing", routing)
    monkeypatch.setattr(agent, "_llm", lambda: llm)


def test_faq_question_never_reaches_the_llm(monkeypatch):
    llm = CountingLLM()
    _use_cloud_llm(monkeypatch, llm)
    assert "5-7 business days" in asyncio.run(services.generate_reply("how long do refunds take", "billing"))
    assert llm.calls == 0


def test_order_question_is_answered_locally(monkeypatch):
    llm = CountingLLM()
    _use_cloud_llm(monkeypatch, llm)
    assert "Order 1002 is processing" in asyncio.run(services.generate_reply("Where is my order 1002?", "shipping"))
    assert llm.calls == 0


def test_unanswerable_question_falls_back_to_the_llm(monkeypatch):
    llm = CountingLLM()
    _use_cloud_llm(monkeypatch, llm)
    assert "llm answer" in asyncio.run(services.generate_reply("zzzz qqqq", "other"))
    assert llm.calls == 1


def test_always_routing_keeps_old_behaviour(monkeypatch):
    llm = CountingLLM()
    _use_cloud_llm(monkeypatch, llm, routing="always")
    asyncio.run(services.generate_reply("how long do refunds take", "billing"))
    assert llm.calls == 1


def test_ollama_converts_messages_and_tool_calls():
    seen = {}

    class Completions:
        async def create(self, **kw):
            seen.update(kw)
            call = NS(id="c1", function=NS(name="search_faq", arguments='{"query": "refund"}'))
            return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])

    llm = agent.OllamaLLM(client=NS(chat=NS(completions=Completions())))
    blocks = asyncio.run(llm.step([
        {"role": "user", "content": "refund?"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "search_faq", "input": {"query": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "found"}]},
    ]))
    assert blocks == [{"type": "tool_use", "id": "c1", "name": "search_faq", "input": {"query": "refund"}}]
    roles = [m["role"] for m in seen["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert seen["messages"][2]["tool_calls"][0]["function"]["name"] == "search_faq"
    assert seen["model"] == settings.ollama_model and len(seen["tools"]) == 2
