# Voice Support Assistant

A small, end-to-end AI service: a customer sends a **voice message**, and the service transcribes it, classifies the intent, lets a **tool-using LLM agent** look up facts (RAG over an FAQ, order status), and returns a text reply.

Built as a hands-on project covering the AI-engineering lifecycle: data and signal processing, classic ML, speech models, agents, evaluation, and production delivery (API, tests, Docker, CI, Kubernetes).

```text
POST /v1/voice  (audio file)
{
  "transcript": "I want a refund for my order",
  "intent": "billing",
  "reply": "[billing] Refunds are processed within 5-7 business days after the return is approved."
}
```

## Architecture

```mermaid
flowchart LR
    A[Audio upload<br/>POST /v1/voice] --> B[Speech-to-text<br/>faster-whisper]
    B --> C[Intent classifier<br/>TF-IDF + LogReg]
    B --> D[Agent loop<br/>max 4 steps]
    D <--> E{{Tools}}
    E --> F[search_faq<br/>TF-IDF retrieval]
    E --> G[check_order_status]
    D --> H[Reply]
    C --> H
    L[(LLM provider<br/>stub or Claude)] <--> D
```

| Stage | File | Notes |
|---|---|---|
| API | `app/main.py`, `app/routers/v1.py` | FastAPI, async, versioned (`/v1`), OpenAPI docs at `/docs` |
| Speech-to-text | `app/stt.py` | faster-whisper (`tiny`), run in a worker thread so the event loop stays free |
| Intent | `app/intent.py` | scikit-learn baseline, trained at startup from `data/intents.csv` |
| Intent (transformer) | `app/intent_hf.py` | DistilBERT fine-tuned with a plain PyTorch loop; compared in `evals/intent_cv.py` (not used by the API) |
| Text-to-speech | `app/tts.py` | `POST /v1/speak`; `TTS_PROVIDER=hf` uses `facebook/mms-tts-eng` (~140 MB), stub returns silence |
| Agent | `app/agent.py` | Provider-agnostic tool-use loop; deterministic stub by default, Claude optional |
| Tools / RAG | `app/tools.py`, `app/rag.py` | FAQ retrieval over `data/faq/faq.md`; fake order lookup |
| Audio DSP | `app/audio/dsp.py` | Spectrogram, telephone-band filter, toy audio fingerprint |

### Design choices
- **Stub by default.** `LLM_PROVIDER=stub` and `STT_PROVIDER=stub` let the API, tests and CI run with no API keys and no heavy models. Real components are switched on with environment variables.
- **Messages use the Anthropic block format** (`text`, `tool_use`, `tool_result`), so the agent loop is the same for the stub and the real provider.
- **Lightweight retrieval first.** TF-IDF with simple plural handling keeps the install small. `retrieve()` in `app/rag.py` is the only function the agent depends on, so a vector database can replace it without touching the agent.
- **Agent safety:** a step limit (4) stops runaway tool loops and falls back to "escalating to a human"; bad tool arguments and unknown tools return an error string instead of crashing.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload        # interactive docs: http://localhost:8000/docs
pytest
```

Try it with a sample recording:

```powershell
curl.exe -F "file=@data/samples/refund.wav;type=audio/wav" http://localhost:8000/v1/voice
```

### Real speech-to-text (Whisper)
```powershell
pip install -r requirements-ml.txt
$env:STT_PROVIDER = "whisper"        # first run downloads the ~75 MB tiny model
uvicorn app.main:app
```

### Real text-to-speech (Hugging Face)
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
$env:TTS_PROVIDER = "hf"
curl.exe -X POST http://localhost:8000/v1/speak -H "Content-Type: application/json" -d "{\"text\":\"Your refund is on its way\"}" --output reply.wav
```
`tests/test_tts.py` also runs a **round trip**: the TTS model speaks a sentence and Whisper transcribes it back (skipped when the heavy packages are not installed, e.g. in CI).

### Real LLM agent (Claude)
```powershell
pip install anthropic
$env:LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "<your key>"
```
> **Status:** this path is implemented but **not yet tested against the live API** (no key was available during development). The stub exercises the same agent loop.

### Docker
```powershell
docker compose up --build            # API on http://localhost:8000
```
The container uses the stub providers, which keeps the image smaller (about 0.6 GB, mostly scikit-learn and SciPy).

### Kubernetes
`k8s/deployment.yaml` defines a 2-replica Deployment with a readiness probe on `/health`, resource requests/limits, and a Service. It has not been applied to a live cluster.

## Evaluation

### Pipeline evals
`python evals/run_evals.py` runs question cases through the pipeline and checks the intent and that the reply contains the expected fact (4/4 pass).
These are **smoke tests**: some eval sentences also appear in the intent training data, so the scores are optimistic and do not measure generalisation.

### Speech-to-text: word error rate
`python evals/wer.py --snr 5` measures Whisper `tiny` on 6 synthetic (Windows TTS) sentences, clean vs. white noise vs. noise + 300-3400 Hz band-pass filter.

| Noise (SNR) | Clean | Noisy | Noisy + band-pass |
|---|---|---|---|
| 20 dB | 0.0% | 2.4% | 2.4% |
| 10 dB | 0.0% | 2.4% | 2.4% |
| 5 dB | 0.0% | 2.4% | 11.9% |
| 0 dB | 0.0% | 16.7% | 14.3% |

With 6 sentences, one wrong word moves WER by about 2.4 points, so the filter's effect is **within noise**: it helped at 0 dB and hurt at 5 dB. The result shows the evaluation method, not real-world accuracy.

### Intent classification
`notebooks/02_intent_baseline_comparison.ipynb` compares logistic regression, linear SVM and naive Bayes with 3-fold stratified cross-validation: all reach **77.8%** against a 33.3% majority baseline. `python evals/intent_cv.py` adds a **fine-tuned DistilBERT** on the same folds: **74.1%** vs 77.8% for TF-IDF + logistic regression. The dataset has only 27 unique sentences, so the gap is a few sentences of noise; treat the numbers as a demonstration of the method, not as evidence that either model is better.

## Visual walkthrough
`docs/walkthrough.html` follows one spoken sentence through every stage (audio, Whisper, intent, agent + retrieval, text-to-speech, delivery), using real captured outputs. Open the file in a browser after cloning, or regenerate it with `python scripts/capture_walkthrough.py` (needs the heavy extras: `requirements-ml.txt` and torch).

## Notebooks
| Notebook | Topic |
|---|---|
| `01_spectrograms.ipynb` | Waveforms and spectrograms (clean / noisy / filtered); fingerprint robustness: identical audio matches 100%, 34% at 5 dB noise, 5% for a different recording |
| `02_intent_baseline_comparison.ipynb` | Model comparison, per-class errors, confusion matrix, DistilBERT fine-tuning |
| `03_stt_wer.ipynb` | WER vs. noise level |

Rebuild and re-run them with `python scripts/make_notebooks.py`. Sample speech comes from `scripts/gen_samples.ps1` (Windows text-to-speech).

## Project layout
```text
app/            FastAPI service, pipeline, agent, tools, RAG, audio DSP
data/           intents.csv, faq/faq.md, sample audio
evals/          run_evals.py (pipeline), wer.py (speech-to-text)
notebooks/      three executed notebooks
tests/          pytest suite (API, agent, tools, DSP, STT, WER helper)
k8s/            Kubernetes manifest
.github/        CI (tests + Docker build)      Jenkinsfile   alternative CI
```

## Known limitations and roadmap
- [x] Async FastAPI service, versioned API, tests
- [x] Whisper speech-to-text
- [x] DSP module, notebooks, WER evaluation
- [x] Intent baseline and model comparison
- [x] Tool-using agent with TF-IDF retrieval
- [x] Docker, CI, Kubernetes manifest
- [ ] Test the Claude provider against the live API; add a second provider (open-source model)
- [ ] Replace TF-IDF with embeddings in a vector database (Chroma or Qdrant)
- [x] Fine-tune a small transformer (DistilBERT) for intents and compare it with the baseline
- [x] Text-to-speech endpoint (`/v1/speak`) with Hugging Face MMS-TTS
- [ ] Wire text-to-speech into `/v1/voice` as an audio reply; noise suppression beyond a band-pass filter
- [ ] Larger, held-out evaluation sets; a larger Whisper model
- [ ] Docker image with the real Whisper model; apply and test the Kubernetes manifest
