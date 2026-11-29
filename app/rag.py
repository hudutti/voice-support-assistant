"""Minimal RAG retrieval over the FAQ using TF-IDF.

Kept dependency-light on purpose. To scale up, swap `retrieve` for a vector database
(Chroma/Qdrant) with embeddings; the agent only depends on this function's signature.
"""
import re
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_STOP = {"the", "a", "an", "is", "are", "to", "of", "my", "i", "do", "how", "what", "when", "can", "want", "for", "and", "or", "on", "in", "it", "you"}


def _tokens(text: str) -> list[str]:
    """Lowercase words with naive plural stripping (refunds -> refund)."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOP]


FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faq" / "faq.md"


@lru_cache(maxsize=1)
def _index():
    chunks = [
        line.strip()
        for line in FAQ_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    vec = TfidfVectorizer(tokenizer=_tokens, lowercase=False, token_pattern=None)
    return chunks, vec, vec.fit_transform(chunks)


def retrieve(query: str, k: int = 2, min_score: float | None = None) -> list[str]:
    from app.config import settings

    if settings.rag_backend == "chroma":
        from app import vectorstore

        return vectorstore.retrieve(query, k) if min_score is None else vectorstore.retrieve(query, k, min_score)
    return retrieve_tfidf(query, k, 0.05 if min_score is None else min_score)


def retrieve_tfidf(query: str, k: int = 2, min_score: float = 0.05) -> list[str]:
    chunks, vec, matrix = _index()
    scores = cosine_similarity(vec.transform([query]), matrix)[0]
    ranked = sorted(zip(scores, chunks), reverse=True)[:k]
    return [text for score, text in ranked if score >= min_score]
