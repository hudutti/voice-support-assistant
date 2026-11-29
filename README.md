# Voice Support Assistant

[![CI](https://github.com/hudutti/voice-support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/hudutti/voice-support-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Voice in, answer out.** A customer sends a voice message on Telegram or to a REST API; the service transcribes it, finds the answer, and replies in text and speech, using your own machine first and an LLM only when it has to.

- **Speech to answer:** Whisper speech-to-text, a scikit-learn intent classifier, a Chroma vector database over an FAQ, and a tool-using agent (FAQ search, order lookup).
- **Local first:** the local tools answer before any LLM is called; an optional local model (Ollama) can handle the rest, so cloud usage can stay at zero.
- **One-command stack:** `docker compose --profile telegram up --build` starts Chroma, the API and the Telegram bot.
- **Engineering basics:** async FastAPI with versioned endpoints and OpenAPI docs, 50 tests, GitHub Actions CI, a Jenkinsfile, a Kubernetes manifest, and evaluations that state their own limits.
- **Learn it:** [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) explains every part step by step; [docs/walkthrough.html](docs/walkthrough.html) follows one sentence through the pipeline.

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
| Telegram bot | `app/telegram_bot.py`, `app/audio/codec.py` | Long-polling bot; replies as text and as an OGG/Opus voice note |
| Text-to-speech | `app/tts.py` | `POST /v1/speak`; `TTS_PROVIDER=hf` uses `facebook/mms-tts-eng` (~140 MB), stub returns silence |
| Agent | `app/agent.py` | Provider-agnostic tool-use loop; deterministic stub by default, Claude optional |
| Tools / RAG | `app/tools.py`, `app/rag.py` | FAQ retrieval over `data/faq/faq.md` (TF-IDF by default); fake order lookup |
| Vector database | `app/vectorstore.py` | Chroma (persistent, cosine, MiniLM embeddings); `RAG_BACKEND=chroma` |
| Audio DSP | `app/audio/dsp.py` | Spectrogram, telephone-band filter, toy audio fingerprint |

### Design choices
- **Stub by default.** `LLM_PROVIDER=stub` and `STT_PROVIDER=stub` let the API, tests and CI run with no API keys and no heavy models. Real components are switched on with environment variables.
- **Messages use the Anthropic block format** (`text`, `tool_use`, `tool_result`), so the agent loop is the same for the stub and the real provider.
- **Two retrieval backends behind one function.** `retrieve()` in `app/rag.py` is the only function the agent depends on. The default is TF-IDF (small install, used in Docker and CI); `RAG_BACKEND=chroma` switches to a real vector database with semantic embeddings.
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

### Real vector database (Chroma)
```powershell
pip install chromadb                 # first query downloads an ~80 MB embedding model
$env:RAG_BACKEND = "chroma"          # index is stored in data/chroma and rebuilt from data/faq/faq.md
```

### Audio replies
`POST /v1/voice?audio_reply=true` also returns the reply as base64 WAV in `reply_audio_b64` (uses `TTS_PROVIDER`, stub by default).
```powershell
$env:STT_PROVIDER="whisper"; $env:TTS_PROVIDER="hf"; $env:RAG_BACKEND="chroma"
```
`tests/test_audio_reply.py::test_full_stack_real_models` runs the whole chain with real models: voice -> Whisper -> Chroma -> agent -> Hugging Face speech -> Whisper reads the spoken reply back.

### Telegram bot
Voice notes and text questions in, answers out (text, plus a spoken voice note). Long polling over HTTPS, so no public URL is needed.
1. In Telegram, message `@BotFather`, send `/newbot`, and copy the token. **Keep it secret** and never commit it.
2. Run the bot with real models (from the project root):
```powershell
$env:TELEGRAM_BOT_TOKEN = "<your token>"
$env:STT_PROVIDER = "whisper"; $env:TTS_PROVIDER = "hf"; $env:RAG_BACKEND = "chroma"
python -m app.telegram_bot
```
Optional: `TELEGRAM_ALLOWED_CHATS=<chat id>,<chat id>` restricts who can use it (otherwise anyone who finds the bot can), and `TELEGRAM_VOICE_REPLIES=false` turns off voice-note replies.
Voice notes over 60 seconds or 5 MB are rejected. The token is never logged: the HTTP library's request logging is turned off because Telegram URLs contain the token.

> **Status:** tested against a simulated Telegram server (`tests/test_telegram_bot.py`, `tests/test_services_split.py`), including real Whisper decoding of an OGG/Opus voice note. In Docker the bot runs as a separate service and calls the API (`API_URL`); without `API_URL` it runs the models itself.

### Real LLM agent (Claude)
```powershell
pip install anthropic
$env:LLM_PROVIDER = "anthropic"
$env:ANTHROPIC_API_KEY = "<your key>"
```
> **Status:** this path is implemented but **not yet tested against the live API** (no key was available during development). The stub exercises the same agent loop.

### Local first: fewer LLM calls
With a real provider configured, `LLM_ROUTING=fallback` (the default) runs the local tools first (FAQ retrieval, order lookup). The LLM is only called when they find nothing, so most questions cost no tokens. `LLM_ROUTING=always` sends every message to the LLM.
`LLM_PROVIDER=ollama` uses a local model instead of a cloud one (`docker compose --profile local-llm up -d`, model set by `OLLAMA_MODEL`, default `llama3.2:3b`).
> **Status:** the routing and the message conversion are unit-tested (`tests/test_local_first_routing.py`); the Ollama path has **not been run against a real local model**.
A study guide that explains every part and the optimisation ideas is in `docs/PROJECT_GUIDE.md`.

### Docker (the full stack)
Three services, one command:

| Service | Image | Role |
|---|---|---|
| `chroma` | `chromadb/chroma:1.5.9` | Vector database server, data in a named volume (survives restarts) |
| `api` | `voice-support-assistant:full` (about 2.8 GB) | FastAPI + real Whisper + Hugging Face TTS + Chroma client; `/health/ready` turns 200 once models are loaded |
| `bot` (profile `telegram`) | same image | Telegram channel; a thin client that calls `api` over HTTP |

```powershell
docker compose up --build -d                       # chroma + api; first start downloads ~300 MB of models into a volume
docker compose --profile telegram up -d bot        # adds the Telegram bot (needs TELEGRAM_BOT_TOKEN)
docker compose down                                # stop (volumes, and so the models and vector index, are kept)
```
Secrets go in a local `.env` file (copy `.env.example`; it is git-ignored) or your shell, never in the repo. Set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` so Claude writes the replies; otherwise the offline stub agent is used.
The small `base` image target (stub models, TF-IDF) is what CI builds: `docker build --target base .`.

Measured on a CPU-only laptop through the running stack: voice note with text reply ~2.3 s, with a spoken reply ~7 s, text question ~0.7 s; cold start (model load) ~90 s after the models are cached.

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

### Retrieval: TF-IDF vs vector database
`python evals/retrieval_eval.py` asks 10 paraphrased questions that avoid the FAQ's own keywords ("money back", "reach a person") and checks that the right entry comes back first.

| Backend | Top-1 accuracy |
|---|---|
| TF-IDF (keyword matching) | 3/10 = 30% |
| Chroma (semantic embeddings) | 9/10 = 90% |

The cases were written once and not tuned, but the set is small (10 questions, 8 FAQ entries). The one miss is "can I talk to someone on the weekend" (the FAQ only lists weekday hours).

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
- [x] Vector database (Chroma) with a TF-IDF vs. embeddings retrieval evaluation
- [x] Fine-tune a small transformer (DistilBERT) for intents and compare it with the baseline
- [x] Text-to-speech endpoint (`/v1/speak`) with Hugging Face MMS-TTS
- [x] Audio replies on `/v1/voice?audio_reply=true`
- [ ] Noise suppression beyond a band-pass filter; a landmark-based audio fingerprint
- [ ] Larger, held-out evaluation sets; a larger Whisper model
- [ ] Docker image with the real models (Whisper, Chroma, TTS); apply and test the Kubernetes manifest
- [x] Telegram bot front end (simulated-server tested; needs a real token to run live)
