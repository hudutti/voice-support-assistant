"""Guard rails so eval data and baselines don't silently regress."""
import csv
import json
from pathlib import Path

from app.config import settings
from app.intent import DATA, train
from app.rag import TfidfRetriever, load_chunks

EVALS = Path(__file__).resolve().parent.parent / "evals"


def _read(path):
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def test_intent_beats_majority_baseline_on_heldout():
    x_tr, y_tr = _read(DATA)
    x_te, y_te = _read(EVALS / "intent_test.csv")
    assert not set(x_tr) & set(x_te)
    acc = sum(p == y for p, y in zip(train().predict(x_te), y_te)) / len(y_te)
    assert acc > 0.5


def test_tfidf_retrieval_hit_at_1():
    cases = json.loads((EVALS / "retrieval_cases.json").read_text())
    r = TfidfRetriever(load_chunks(settings.faq_path))
    hits = sum(bool(h := r.search(c["q"], 1)) and h[0].startswith(c["section"] + ":") for c in cases)
    assert hits / len(cases) >= 0.8
