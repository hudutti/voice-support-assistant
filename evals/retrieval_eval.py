"""Retrieval quality: does the right FAQ entry come back first? TF-IDF vs Chroma on paraphrased questions.

The queries deliberately avoid the FAQ's own keywords (e.g. "money back" instead of "refund").
Usage: python evals/retrieval_eval.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import rag  # noqa: E402
from app.config import settings  # noqa: E402

CASES = [
    ("I want my money back", "Refunds are processed"),
    ("what is your return policy", "Refunds are processed"),
    ("how long until I get my package", "Delivery usually takes"),
    ("what time can I reach a person", "Support is available"),
    ("can I talk to someone on the weekend", "Support is available"),
    ("I can't remember my login secret", "Forgot password"),
    ("stop charging me every month", "cancel your subscription"),
    ("where can I find my bill", "Invoices are emailed"),
    ("the program crashes when it opens", "error on startup"),
    ("update the address on my payment details", "billing address"),
]


def score(fn) -> tuple[int, list[bool]]:
    hits = []
    for query, expected in CASES:
        top = fn(query, k=1)
        hits.append(bool(top) and expected in top[0])
    return sum(hits), hits


if __name__ == "__main__":
    settings.chroma_path = tempfile.mkdtemp(prefix="chroma_eval_")
    settings.rag_backend = "chroma"
    from app import vectorstore  # noqa: E402

    results = {"tfidf": score(rag.retrieve_tfidf), "chroma": score(vectorstore.retrieve)}
    print(f"{'query':45s} tfidf  chroma")
    for i, (q, _) in enumerate(CASES):
        print(f"{q:45s} {'ok' if results['tfidf'][1][i] else '--':5s}  {'ok' if results['chroma'][1][i] else '--'}")
    n = len(CASES)
    for name, (hit, _) in results.items():
        print(f"\n{name:7s} top-1 accuracy: {hit}/{n} = {hit / n:.0%}")
