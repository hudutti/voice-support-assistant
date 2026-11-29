"""Tools the agent can call. TOOL_SPECS follow the Anthropic tool-use schema."""
from app.rag import retrieve

ORDERS = {"1001": "shipped, arriving in 2 days", "1002": "processing", "1003": "delivered"}

TOOL_SPECS = [
    {
        "name": "search_faq",
        "description": "Search the support FAQ for policies and how-to answers.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "check_order_status",
        "description": "Look up the status of an order by its numeric order id.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
]


async def search_faq(query: str) -> str:
    hits = retrieve(query)
    return "\n".join(hits) if hits else "No FAQ entry found."


async def check_order_status(order_id: str) -> str:
    status = ORDERS.get(order_id)
    return f"Order {order_id} is {status}." if status else f"Order {order_id} not found."


async def run_tool(name: str, args: dict) -> str:
    fn = {"search_faq": search_faq, "check_order_status": check_order_status}.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    try:
        return await fn(**args)
    except TypeError as exc:  # model passed bad arguments
        return f"Bad arguments for {name}: {exc}"
