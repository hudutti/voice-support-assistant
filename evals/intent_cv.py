"""Cross-validated comparison: TF-IDF + logistic regression vs fine-tuned DistilBERT (same folds)."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.intent_hf import TransformerIntent  # noqa: E402


def run(n_splits: int = 3, epochs: int = 12) -> dict[str, float]:
    df = pd.read_csv(ROOT / "data" / "intents.csv").drop_duplicates().reset_index(drop=True)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    hits = {"tfidf+logreg": 0, "distilbert": 0}
    for train, test in cv.split(df.text, df.label):
        xtr, ytr, xte, yte = df.text[train], df.label[train], df.text[test], df.label[test]
        base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)).fit(xtr, ytr)
        hits["tfidf+logreg"] += (base.predict(xte) == yte).sum()
        tr = TransformerIntent(df.label.tolist(), epochs=epochs).fit(xtr, ytr)
        hits["distilbert"] += sum(p == t for p, t in zip(tr.predict(xte), yte))
    return {k: v / len(df) for k, v in hits.items()}


if __name__ == "__main__":
    for name, acc in run().items():
        print(f"{name:14s} {acc:.1%}")
