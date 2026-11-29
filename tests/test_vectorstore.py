import pytest

pytest.importorskip("chromadb")
from app import rag, vectorstore  # noqa: E402
from app.config import settings  # noqa: E402


@pytest.fixture()
def chroma(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "rag_backend", "chroma")
    vectorstore._collection.cache_clear()
    yield
    vectorstore._collection.cache_clear()


def test_semantic_match_without_shared_keywords(chroma):
    assert "Refunds" in vectorstore.retrieve("I want my money back", k=1)[0]
    assert "Support is available" in vectorstore.retrieve("what time can I reach a person", k=1)[0]


def test_unrelated_query_returns_nothing(chroma):
    assert vectorstore.retrieve("quantum chromodynamics lattice gauge theory") == []


def test_rag_dispatches_to_chroma(chroma):
    assert "Refunds" in rag.retrieve("money back", k=1)[0]


def test_index_removes_stale_entries(chroma, monkeypatch):
    vectorstore._collection()
    monkeypatch.setattr(vectorstore, "_faq_chunks", lambda: ["Only entry left."])
    vectorstore._collection.cache_clear()
    assert vectorstore._collection().count() == 1
