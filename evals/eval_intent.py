"""Intent accuracy on a held-out set (evals/intent_test.csv, never used for training)."""
import csv
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.intent import DATA, train  # noqa: E402

TEST = Path(__file__).parent / "intent_test.csv"


def read(path):
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    return [r["text"] for r in rows], [r["label"] for r in rows]


if __name__ == "__main__":
    x_train, y_train = read(DATA)
    x_test, y_test = read(TEST)
    assert not set(x_train) & set(x_test), "train/test overlap"
    pred = list(train().predict(x_test))
    acc = sum(p == y for p, y in zip(pred, y_test)) / len(y_test)
    majority = Counter(y_train).most_common(1)[0][1] / len(y_train)
    print(f"train={len(y_train)} test={len(y_test)}  majority-class baseline={majority:.1%}")
    print(f"TF-IDF + logistic regression accuracy: {acc:.1%}\n")
    print(classification_report(y_test, pred, zero_division=0))
    for t, p, y in zip(x_test, pred, y_test):
        if p != y:
            print(f"MISS  {t!r}: predicted {p}, expected {y}")
