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
- [ ] Whisper STT (faster-whisper, in thread)
- [x] DSP module (spectrogram, bandpass, fingerprint) in app/audio; notebook TODO
- [x] sklearn baseline in app/intent.py; transformer comparison TODO
- [ ] LLM agent + tool use + RAG (Chroma), 2 providers
- [x] eval harness (python evals/run_evals.py); WER TODO
- [x] CI (GitHub Actions, Jenkinsfile), k8s/deployment.yaml
