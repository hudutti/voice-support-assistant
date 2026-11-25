"""scikit-learn baseline intent classifier (TF-IDF + logistic regression)."""
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parent.parent / "data" / "intents.csv"


def train():
    rows = list(csv.DictReader(DATA.open(encoding="utf-8")))
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    model.fit([r["text"] for r in rows], [r["label"] for r in rows])
    return model
