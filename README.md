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
- [x] DSP module (spectrogram, bandpass, fingerprint) in app/audio; notebooks/01_spectrograms.ipynb
- [x] sklearn baseline in app/intent.py; notebooks/02 compares sklearn models (transformer cell optional, needs torch)
- [x] Agent loop with tool use + TF-IDF RAG (app/agent.py, app/rag.py); LLM_PROVIDER=anthropic untested (needs key); vector DB TODO
- [x] eval harness (python evals/run_evals.py); `python evals/wer.py --snr 5` (WER clean vs noisy vs band-pass) + notebooks/03_stt_wer.ipynb
- [x] CI (GitHub Actions, Jenkinsfile), k8s/deployment.yaml

## Notebooks
Regenerate and re-execute with `python scripts/make_notebooks.py` (needs `requirements-ml.txt`).
Sample speech is generated with Windows TTS: `scripts/gen_samples.ps1`.
