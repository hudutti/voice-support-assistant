"""Vector database retrieval with Chroma (persistent, cosine similarity, MiniLM embeddings).

Enable with RAG_BACKEND=chroma. The FAQ is (re)indexed on first use; entries are keyed by a hash
of their text, so editing data/faq/faq.md updates the index and removes stale entries.
"""
import hashlib
import time
from functools import lru_cache

from app.config import settings


def _faq_chunks() -> list[str]:
    from app.rag import FAQ_PATH

    return [
        line.strip()
        for line in FAQ_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _client(chromadb):
    if not settings.chroma_host:
        return chromadb.PersistentClient(path=settings.chroma_path)
    last = None
    for _ in range(30):  # the Chroma container may still be starting
        try:
            client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
            client.heartbeat()
            return client
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2)
    raise RuntimeError(f"Chroma server at {settings.chroma_host}:{settings.chroma_port} is not reachable") from last


@lru_cache(maxsize=1)
def _collection():
    import chromadb

    client = _client(chromadb)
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
