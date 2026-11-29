"""Vector database retrieval with Chroma (persistent, cosine similarity, MiniLM embeddings).

Enable with RAG_BACKEND=chroma. The FAQ is (re)indexed on first use; entries are keyed by a hash
of their text, so editing data/faq/faq.md updates the index and removes stale entries.
"""
import hashlib
from functools import lru_cache

from app.config import settings


def _faq_chunks() -> list[str]:
    from app.rag import FAQ_PATH

    return [
        line.strip()
        for line in FAQ_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


@lru_cache(maxsize=1)
def _collection():
    import chromadb

    client = chromadb.PersistentClient(path=settings.chroma_path)
    col = client.get_or_create_collection("faq", metadata={"hnsw:space": "cosine"})
    chunks = _faq_chunks()
    ids = [hashlib.sha1(c.encode()).hexdigest()[:16] for c in chunks]
    stale = set(col.get()["ids"]) - set(ids)
    if stale:
        col.delete(ids=list(stale))
    col.upsert(ids=ids, documents=chunks)
    return col


def retrieve(query: str, k: int = 2, min_score: float = 0.25) -> list[str]:
    res = _collection().query(query_texts=[query], n_results=k)
    return [doc for doc, dist in zip(res["documents"][0], res["distances"][0]) if 1 - dist >= min_score]
