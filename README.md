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
- [x] eval harness (python evals/run_evals.py); WER TODO
- [x] CI (GitHub Actions, Jenkinsfile), k8s/deployment.yaml
