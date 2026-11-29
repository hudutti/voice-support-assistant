"""Retrieval hit@1 / hit@2: does the right FAQ section come back? TF-IDF vs Chroma.

    python evals/eval_retrieval.py
Chroma downloads a small embedding model on first use.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.rag import ChromaRetriever, TfidfRetriever, load_chunks  # noqa: E402

CASES = json.loads((Path(__file__).parent / "retrieval_cases.json").read_text())


def score(retriever, name: str) -> None:
    h1 = h2 = 0
    for c in CASES:
        hits = retriever.search(c["q"], 2)
        h1 += bool(hits) and hits[0].startswith(c["section"] + ":")
        h2 += any(h.startswith(c["section"] + ":") for h in hits)
        if not hits or not hits[0].startswith(c["section"] + ":"):
            print(f"  [{name}] miss: {c['q']!r} -> {hits[0][:30] if hits else 'nothing'}")
    n = len(CASES)
    print(f"{name:<8} hit@1 {h1}/{n} ({h1 / n:.0%})   hit@2 {h2}/{n} ({h2 / n:.0%})")


if __name__ == "__main__":
    chunks = load_chunks(settings.faq_path)
    score(TfidfRetriever(chunks), "tfidf")
    try:
        score(ChromaRetriever(chunks), "chroma")
    except Exception as e:  # offline or chromadb missing
        print(f"chroma skipped: {e}")
