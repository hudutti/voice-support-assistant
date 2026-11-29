"""Retrieval over the FAQ. Default backend is TF-IDF (no downloads); Chroma is optional."""
import re
from functools import lru_cache
from pathlib import Path

from app.config import settings


def load_chunks(path: str) -> list[str]:
    """Split a markdown FAQ into one chunk per '## Heading' section."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent.parent / p  # relative to project root, not cwd
    parts = re.split(r"^## ", p.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]
    chunks = []
    for part in parts:
        title, _, body = part.strip().partition("\n")
        chunks.append(f"{title}: {body.strip()}".replace("\n", " "))
    return chunks


class TfidfRetriever:
    def __init__(self, chunks: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        # char n-grams so "refund" matches "Refunds" without a stemmer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self.matrix = self.vec.fit_transform(chunks)

    def search(self, query: str, k: int = 2) -> list[str]:
        scores = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        top = scores.argsort()[::-1][:k]
        if not len(top) or scores[top[0]] < 0.05:
            return []
        # keep only hits close to the best one, so weak matches don't pollute the context
        return [self.chunks[i] for i in top if scores[i] >= 0.6 * scores[top[0]]]


class ChromaRetriever:
    """Needs `pip install chromadb`. First use downloads Chroma's default embedding model.

    CHROMA_HOST set -> talks to a Chroma server (docker compose); otherwise in-memory.
    """

    def __init__(self, chunks: list[str]):
        import chromadb

        if settings.chroma_host:
            client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        else:
            client = chromadb.Client()
        self.collection = client.get_or_create_collection("faq")
        self.collection.upsert(documents=chunks, ids=[str(i) for i in range(len(chunks))])

    def search(self, query: str, k: int = 2) -> list[str]:
        res = self.collection.query(query_texts=[query], n_results=k)
        # drop weak matches: FAQ questions score <= 1.3, off-topic ones >= 1.7 (see README)
        return [d for d, dist in zip(res["documents"][0], res["distances"][0]) if dist <= settings.rag_max_distance]


@lru_cache
def get_retriever():
    chunks = load_chunks(settings.faq_path)
    if settings.rag_backend == "chroma":
        return ChromaRetriever(chunks)
    return TfidfRetriever(chunks)


def search_faq_sync(query: str, k: int | None = None) -> str:
    hits = get_retriever().search(query, k or settings.rag_top_k)
    return "\n".join(hits) if hits else "No FAQ entry found."
