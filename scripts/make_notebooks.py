"""Builds and executes the three notebooks in notebooks/. Run from the project root."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

OUT = Path(__file__).resolve().parent.parent / "notebooks"
SETUP = "import sys, pathlib\nROOT = pathlib.Path.cwd().parent\nsys.path.insert(0, str(ROOT))\n%matplotlib inline"


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    return n


NB1 = [
    ("md", "# 01 - Audio signal processing\nSpectrograms, a telephone-band filter and a toy audio fingerprint on a synthetic speech sample.\nCode lives in `app/audio/dsp.py`."),
    ("code", SETUP + """
import numpy as np, matplotlib.pyplot as plt
from scipy.io import wavfile
from app.audio.dsp import spectrogram, bandpass, fingerprint
from evals.wer import add_noise

sr, x = wavfile.read(ROOT / "data/samples/wer/s1.wav")
x = x.astype(float); x /= np.abs(x).max()
noisy = add_noise(x, snr_db=5)
clean_bp = bandpass(noisy, sr)
print(sr, "Hz,", len(x) / sr, "s")"""),
    ("md", "## Waveform and spectrogram: clean vs noisy vs band-passed\nWhite noise fills every frequency bin; the 300-3400 Hz band-pass removes the noise outside the speech range."),
    ("code", """fig, axes = plt.subplots(2, 3, figsize=(15, 6))
for col, (name, sig) in enumerate([("clean", x), ("noisy (5 dB SNR)", noisy), ("noisy + band-pass", clean_bp)]):
    t = np.arange(len(sig)) / sr
    axes[0, col].plot(t, sig, lw=0.4); axes[0, col].set_title(name)
    f, tt, s = spectrogram(sig, sr)
    axes[1, col].pcolormesh(tt, f, s, shading="auto", vmin=-100, vmax=-20)
    axes[1, col].set_xlabel("time (s)")
axes[0, 0].set_ylabel("amplitude"); axes[1, 0].set_ylabel("Hz")
plt.tight_layout(); plt.show()"""),
    ("md", "## Fingerprint robustness\nThe fingerprint keeps the strongest frequency bins per time frame. A good fingerprint of the *same* recording should overlap strongly even with noise, and little with a different recording."),
    ("code", """def overlap(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)

other_sr, other = wavfile.read(ROOT / "data/samples/wer/s4.wav")
other = other.astype(float); other /= np.abs(other).max()
fp = fingerprint(x, sr)
print("same audio, clean      :", round(overlap(fp, fingerprint(x.copy(), sr)), 3))
print("same audio, 20 dB noise:", round(overlap(fp, fingerprint(add_noise(x, 20), sr)), 3))
print("same audio,  5 dB noise:", round(overlap(fp, fingerprint(noisy, sr)), 3))
print("different recording    :", round(overlap(fp, fingerprint(other, other_sr)), 3))"""),
    ("md", "**Takeaway:** the toy fingerprint degrades quickly with noise because it uses raw frame-wise peaks. Production systems (Shazam-style) hash *pairs* of peaks across time (landmarks), which tolerates noise and clipping far better - a natural next step."),
]

NB2 = [
    ("md", "# 02 - Intent classification: model comparison\nCompares classic scikit-learn models on `data/intents.csv` with stratified cross-validation.\n\n**Caveat:** the dataset is tiny (~40 short sentences), so scores are noisy and optimistic; this notebook is about the *method* (CV, per-class errors, comparing against a baseline)."),
    ("code", SETUP + """
import pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

df = pd.read_csv(ROOT / "data/intents.csv").drop_duplicates()
print(len(df), "rows"); print(df.label.value_counts())"""),
    ("code", """models = {
    "majority baseline": DummyClassifier(strategy="most_frequent"),
    "tfidf + logreg": LogisticRegression(max_iter=1000),
    "tfidf + linear SVM": LinearSVC(),
    "tfidf + naive bayes": MultinomialNB(),
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
rows = []
for name, clf in models.items():
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), clf)
    s = cross_val_score(pipe, df.text, df.label, cv=cv, scoring="accuracy")
    rows.append((name, s.mean(), s.std()))
res = pd.DataFrame(rows, columns=["model", "acc_mean", "acc_std"]).sort_values("acc_mean", ascending=False)
res"""),
    ("code", """best = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
pred = cross_val_predict(best, df.text, df.label, cv=cv)
print(classification_report(df.label, pred))
ConfusionMatrixDisplay.from_predictions(df.label, pred, cmap="Blues"); None"""),
    ("md", "## Transformer comparison: fine-tuned DistilBERT\nFine-tunes `distilbert-base-uncased` with a plain PyTorch loop (`app/intent_hf.py`) on the same 3 folds. Needs `torch` and `transformers`; the cell skips itself otherwise (~2 minutes on CPU)."),
    ("code", """try:
    from evals.intent_cv import run
    for name, acc in run().items():
        print(f"{name:14s} {acc:.1%}")
except ImportError:
    print("torch/transformers not installed - skipping. pip install torch transformers")"""),
    ("md", "**Takeaway:** with only 27 training sentences the pretrained transformer does not beat TF-IDF + logistic regression (a few sentences' difference is noise). Transformers pay off with more labelled data or when wording varies a lot; the comparison method is the point here."),
]

NB3 = [
    ("md", "# 03 - Speech-to-text: word error rate (WER)\nWhisper (`tiny`) on 6 synthetic Windows-TTS sentences, clean vs white noise at several SNRs, with and without the band-pass filter from notebook 01.\n\n**Caveat:** 6 sentences and synthetic speech - good for comparing conditions, not for claiming real-world accuracy."),
    ("code", SETUP + """
import matplotlib.pyplot as plt, pandas as pd
from evals.wer import evaluate
from app.config import settings
settings.stt_provider = "whisper"

rows = []
for snr in [20, 10, 5, 0]:
    scores, *_ = await evaluate(snr)
    rows.append({"snr_db": snr, **scores})
df = pd.DataFrame(rows).set_index("snr_db"); df"""),
    ("code", """ax = (df * 100).plot(marker="o", figsize=(7, 4))
ax.set_ylabel("WER (%)"); ax.set_xlabel("SNR (dB) - lower = noisier"); ax.invert_xaxis()
ax.set_title("Whisper tiny WER vs noise"); ax.grid(alpha=0.3); plt.show()"""),
    ("md", "**Reading the plot:** WER rises as noise increases. Where the filtered curve sits below the noisy one, the band-pass helped; where it does not, it did not - with this little data, differences of one word are within noise. A larger Whisper model (`base`/`small`) would be the first thing to try."),
]

for name, cells in [("01_spectrograms", NB1), ("02_intent_baseline_comparison", NB2), ("03_stt_wer", NB3)]:
    n = nb(cells)
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(n, timeout=900, resources={"metadata": {"path": str(OUT)}}).execute()
    nbf.write(n, OUT / f"{name}.ipynb")
    print("wrote", name)
