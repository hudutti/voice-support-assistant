import asyncio
from types import SimpleNamespace as NS

from app import agent
from app.config import settings
from app.rag import get_retriever, load_chunks, search_faq_sync


def test_load_chunks():
    chunks = load_chunks(settings.faq_path)
    assert len(chunks) >= 6
    assert chunks[0].startswith("Refunds: Refunds are processed")


def test_retrieval_matches_inflected_words():
    assert "5-7 business days" in search_faq_sync("I want a refund for my order", k=1)
    assert "Forgot password" in search_faq_sync("I lost my password", k=1)
    assert "Express delivery" in search_faq_sync("how long does shipping delivery take", k=1)


def test_retrieval_no_match():
    assert search_faq_sync("zzzqqq xxyyww") == "No FAQ entry found."


def test_retriever_is_cached():
    assert get_retriever() is get_retriever()


class FakeAnthropic:
    """First call asks for the tool, second call answers using the tool result."""

    def __init__(self):
        self.calls = []
        self.messages = NS(create=self.create)

    async def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            block = NS(type="tool_use", id="t1", name="search_faq", input={"query": "refund"})
            return NS(stop_reason="tool_use", content=[block])
        result = kw["messages"][-1]["content"][0]["content"]
        return NS(stop_reason="end_turn", content=[NS(type="text", text=f"Answer: {result}")])


def test_anthropic_tool_loop():
    client = FakeAnthropic()
    out = asyncio.run(agent.anthropic_reply("I want a refund", "billing", client=client))
    assert "5-7 business days" in out
    assert len(client.calls) == 2


class FakeOpenAI:
    def __init__(self):
        self.n = 0
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.n += 1
        if self.n == 1:
            call = NS(id="c1", function=NS(name="search_faq", arguments='{"query": "password"}'))
            msg = NS(tool_calls=[call], content=None)
        else:
            msg = NS(tool_calls=None, content="Use Forgot password.")
        return NS(choices=[NS(message=msg)])


def test_openai_tool_loop():
    client = FakeOpenAI()
    out = asyncio.run(agent.openai_reply("reset my password", "account", client=client))
    assert out == "Use Forgot password."
    assert client.n == 2


def test_provider_failure_falls_back_to_stub(monkeypatch):
    async def boom(text, intent):
        raise RuntimeError("api down")

    monkeypatch.setitem(agent.PROVIDERS, "anthropic", boom)
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    out = asyncio.run(agent.generate_reply("I want a refund", "billing"))
    assert out.startswith("[billing]") and "Refunds" in out


def test_ollama_provider_uses_local_model_and_tools():
    from app.agent import PROVIDERS, ollama_reply

    assert PROVIDERS["ollama"] is ollama_reply
    seen = {}

    class Completions:
        async def create(self, **kw):
            seen.update(kw)
            msg = NS(content=" Refunds take 5-7 days. ", tool_calls=None)
            return NS(choices=[NS(message=msg)])

    client = NS(chat=NS(completions=Completions()))
    assert asyncio.run(ollama_reply("refund?", "billing", client=client)) == "Refunds take 5-7 days."
    assert seen["model"] == settings.ollama_model and seen["tools"]


def test_fallback_routing_skips_llm_when_faq_answers(monkeypatch):
    calls = []

    async def fake_llm(text, intent):
        calls.append(text)
        return "llm answer"

    monkeypatch.setitem(agent.PROVIDERS, "ollama", fake_llm)
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_routing", "fallback")
    assert "5-7 business days" in asyncio.run(agent.generate_reply("I want a refund for my order", "billing"))
    assert calls == []  # answered locally, zero LLM calls
    assert asyncio.run(agent.generate_reply("zzzqqq xxyyww", "other")) == "llm answer"
    assert calls == ["zzzqqq xxyyww"]  # only the unanswerable question reached the LLM


def test_stub_escalates_when_no_faq_match():
    assert "human agent" in asyncio.run(agent.stub_reply("zzzqqq xxyyww", "other"))
