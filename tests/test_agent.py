import asyncio

from app.agent import run_agent
from app.rag import retrieve
from app.tools import run_tool


def test_rag_finds_refund_policy():
    assert "5-7 business days" in retrieve("how long do refunds take")[0]


def test_rag_returns_nothing_for_unrelated():
    assert retrieve("zzzz qqqq") == []


def test_tool_order_status():
    assert "shipped" in asyncio.run(run_tool("check_order_status", {"order_id": "1001"}))
    assert "not found" in asyncio.run(run_tool("check_order_status", {"order_id": "9999"}))


def test_tool_bad_args_and_unknown():
    assert "Bad arguments" in asyncio.run(run_tool("search_faq", {"wrong": 1}))
    assert "Unknown tool" in asyncio.run(run_tool("nope", {}))


def test_agent_routes_order_question_to_order_tool():
    assert "Order 1002 is processing" in asyncio.run(run_agent("Where is my order 1002?"))


def test_agent_uses_rag_for_policy_question():
    assert "Forgot password" in asyncio.run(run_agent("I forgot my password"))


def test_agent_stops_after_max_steps():
    class Loop:
        async def step(self, messages):
            return [{"type": "tool_use", "id": "x", "name": "search_faq", "input": {"query": "a"}}]

    assert "escalating" in asyncio.run(run_agent("hi", llm=Loop()))


def test_agent_gives_polite_answer_when_nothing_found():
    reply = asyncio.run(run_agent("What is the current weather?"))
    assert "don't have information" in reply and "No FAQ entry" not in reply
