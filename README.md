# Voice Support Assistant

FastAPI service: voice message -> speech-to-text -> intent -> LLM agent (tools/RAG) -> reply.

## Run
    python -m venv .venv && .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload     # docs at /docs
    pytest

## Docker
    docker compose up --build

## Roadmap
- [x] Async FastAPI skeleton, versioned API, tests
- [x] Whisper STT (set STT_PROVIDER=whisper; pip install -r requirements-ml.txt)
- [x] DSP module (spectrogram, bandpass, fingerprint) in app/audio; notebook TODO
- [x] sklearn baseline in app/intent.py; transformer comparison TODO
- [x] LLM agent + tool use + RAG, 2 providers (app/agent.py, app/rag.py)
  - LLM_PROVIDER=stub|anthropic|openai (keys in .env, see .env.example; failures fall back to stub)
  - RAG_BACKEND=tfidf (default, no downloads) or chroma (pip install chromadb)
  - the model calls the `search_faq` tool over data/faq/faq.md before answering
- [x] eval harness: end-to-end (evals/run_evals.py), WER, intent accuracy, retrieval (see Results)
- [x] CI (GitHub Actions, Jenkinsfile), k8s/deployment.yaml

## Results
Reproduce with `python evals/eval_wer.py`, `eval_intent.py`, `eval_retrieval.py`.

**Speech-to-text (Whisper, WER)**: 10 synthetic clips (Windows SAPI TTS, 66 words), so absolute
numbers are optimistic and the sample is small. White noise added at 5 dB SNR.

| model | clean | noisy | noisy + band-pass |
|-------|-------|-------|-------------------|
| tiny  | 1.5%  | 13.6% | 12.1%             |
| base  | 0.0%  | 3.0%  | 9.1%              |

Noise hurts `tiny` far more than `base`. The 300-3400 Hz band-pass helped `tiny` slightly
but made `base` worse, so it is not a free win; it needs real call audio to judge.

**Intent classification** (TF-IDF + logistic regression, 34 train / 24 held-out hand-written
examples, 4 classes): **70.8%** accuracy vs 26.5% majority baseline. Misses are mostly short or
reworded phrases ("good morning", "the box arrived broken"), which motivates comparing a
fine-tuned transformer (next).

**Retrieval over the FAQ** (13 questions, hit@1): TF-IDF **85%**, Chroma with MiniLM
embeddings **100%**. TF-IDF fails on paraphrases with no shared words ("stop paying every
month" -> cancel subscription).
