# Voice Support Assistant: the complete study guide

Goal: after reading this you can explain every part of the project, defend every choice, and answer
"how would you improve / optimise it?" without notes.

Rule for yourself: never say a number or a claim you cannot trace to a file or a command in this guide.

---

## 1. The 30-second explanation (memorise this)

> "It is a customer-support assistant. A customer sends a voice message on Telegram. My service turns the
> speech into text with Whisper, classifies the intent with a small scikit-learn model, and searches an FAQ
> with a Chroma vector database. If the FAQ has the answer, it replies straight away. Only if the FAQ has
> no answer does it call an LLM agent, and that is optional and can be a local model. Everything runs in
> Docker on my own PC, so almost no cloud or Claude tokens are used."

## 2. The 2-minute explanation (the same story with the "why")

1. **Problem:** support teams get voice messages and repeat the same answers.
2. **Input:** a Telegram bot receives text or a voice note (also available as a REST API: `POST /v1/voice`).
3. **Speech to text:** faster-whisper (Whisper) runs on the CPU, in a worker thread so the server never blocks.
4. **Intent:** TF-IDF + logistic regression predicts billing, shipping, technical or other. Fast, tiny, explainable.
5. **Knowledge:** the FAQ is split into entries and stored as embeddings in Chroma. A question is matched by meaning, not by words.
6. **Decision:** Chroma returns a distance. If it is under 1.5 the FAQ answers directly. If not, the question goes to the LLM agent (if enabled) or to a human.
7. **Why:** local work is free, fast and private; an LLM is slow, costs tokens, and can invent things. So the LLM is the exception, not the rule.
8. **Proof:** evals measure each stage (WER, intent accuracy, retrieval hit rate), and 21 tests protect the code.

---

## 3. The flow, step by step (dummy-proof)

```
Telegram message
   |
   v
[bot container] app/channels/telegram.py      <- polls Telegram, downloads the voice file
   |
   +-- voice? --> app/stt.py (Whisper)         <- LOCAL (CPU)      text out
   |
   v
app/services.py -> app/intent.py               <- LOCAL (scikit-learn)  "billing"
   |
   v
app/agent.py generate_reply()
   |
   +-- app/rag.py -> Chroma server             <- LOCAL (Docker)   best FAQ entry + distance
   |
   +-- distance <= 1.5 ?  YES -> reply from FAQ (no LLM, 0 tokens)
   |                      NO  -> LLM provider set? -> ollama (local) | anthropic/openai (cloud)
   |                                    not set   -> "I will pass you to a human agent"
   v
Telegram reply
```

Memory trick: **"Hear, Label, Look up, Decide, Answer."**
Hear = Whisper. Label = intent. Look up = Chroma. Decide = distance rule. Answer = FAQ or LLM.

---

## 4. Every part: what it is, why it is here, where it lives

### 4.1 FastAPI service (`app/main.py`, `app/routers/v1.py`, `app/schemas.py`)
- **What:** a web API. `GET /health` says it is alive. `POST /v1/voice` takes an audio file and returns `{transcript, intent, reply}`.
- **Why FastAPI:** async by default, automatic OpenAPI docs at `/docs`, Pydantic validation. The job posting asks for exactly this.
- **Async in one sentence:** while Whisper works in a thread, the server can still answer other requests.
- **Versioning:** the `/v1` prefix lets you change the API later without breaking old clients.

### 4.2 Speech-to-text (`app/stt.py`)
- **What:** faster-whisper, model `tiny` by default, int8 on CPU.
- **Numbers (from the README, 10 synthetic clips, 66 words):**

| model | clean | noisy (5 dB) | noisy + band-pass |
|---|---|---|---|
| tiny | 1.5% | 13.6% | 12.1% |
| base | 0.0% | 3.0% | 9.1% |

- **How to say it honestly:** "The clips are synthetic Windows TTS, so the numbers are optimistic and the sample is small. Noise hurts `tiny` far more than `base`. The band-pass helped `tiny` slightly but hurt `base`, so it is not a free win."
- **WER** = word error rate = (substitutions + deletions + insertions) / reference words.

### 4.3 Audio processing (`app/audio/dsp.py`, notebook 01)
- **What:** spectrogram (time-frequency picture of sound), band-pass filter 300-3400 Hz (the telephone voice band), audio fingerprint.
- **Why:** the job posting lists spectral representations, filtering and fingerprinting.
- **Honest limit:** noise suppression here is only a filter, not an ML denoiser.

### 4.4 Intent classifier (`app/intent.py`, `data/intents.csv`)
- **What:** TF-IDF (word importance) + logistic regression. 34 training and 24 held-out examples, 4 classes.
- **Numbers:** TF-IDF 70.8% (majority baseline 26.5%); MiniLM embeddings + logistic regression 100%; DistilBERT fine-tuned 97.2% +/- 2.0% (mean of 3 seeds).
- **How to say it honestly:** "With 24 test examples one example is about 4 points, so the two transformer results are within noise. Both clearly beat TF-IDF on reworded phrases. I would need a larger labelled set to rank them."
- **Why keep TF-IDF in production:** it is tiny, instant, needs no downloads, and the intent label is not what decides the answer in this design. That is a trade-off, say it out loud.

### 4.5 FAQ retrieval / RAG (`app/rag.py`, `data/faq/faq.md`)
- **RAG** = Retrieval-Augmented Generation: fetch the relevant facts first, then answer from them.
- **Embedding:** text turned into numbers so similar meanings are close together. Chroma uses a small MiniLM model locally.
- **Distance:** smaller = closer. I measured: real FAQ questions scored at most 1.28, off-topic ones at least 1.72. The cut-off 1.5 sits in the gap.
- **Numbers:** hit@1 on 13 questions: TF-IDF 85% (11/13), Chroma 100% (13/13). TF-IDF fails on paraphrases ("stop paying every month" -> cancel subscription).
- **Honest limit:** only 6 FAQ entries; a vector DB is more than strictly needed today, it pays off as the FAQ grows.
- **Alternatives:** FAISS (library), Qdrant (production), pgvector (if you already run Postgres).

### 4.6 The agent / tool use (`app/agent.py`)
- **Agent** = an LLM that can call tools. Here the one tool is `search_faq`. The model asks for it, we run it, we hand the result back, the model writes the answer. Capped at 4 steps.
- **Providers:** `stub` (no LLM), `ollama` (local), `anthropic`, `openai`. If a provider fails, we fall back to the stub reply.
- **The key design decision (`LLM_ROUTING=fallback`):** the FAQ is searched first. The LLM is called only when the FAQ has no answer. `always` restores the old "LLM every time" behaviour.

### 4.7 Telegram channel (`app/channels/telegram.py`)
- **What:** long polling against the Bot API with `httpx`. No public URL, no webhook, nothing to expose.
- **Flow:** `getUpdates` -> if voice, `getFile` + download -> pipeline -> `sendMessage`.
- **Safety:** one bad message does not stop the loop; a 401 (bad token) exits with a clear message instead of retrying forever.
- **Secret handling:** the token lives in `.env` (git-ignored, excluded from Docker images). If a token ever appears in a chat or a commit, revoke it in @BotFather.

### 4.8 Docker (`Dockerfile`, `docker-compose.yml`)
- **Three services:** `chroma` (vector DB, data in a volume), `api` (FastAPI), `bot` (Telegram). Optional `ollama` (+ `ollama-pull`) behind the `local-llm` profile.
- **One Dockerfile, two targets** (`api`, `bot`): they share one `base` stage, so dependencies are installed once.
- **Why it matters:** the whole stack starts with one command and behaves the same on any PC. This is how we migrated the project.
- **Commands to know:**
  - `docker compose up -d` start everything; `docker compose ps` see state; `docker compose logs -f bot` follow the bot.
  - `docker compose --profile local-llm up -d` also start the local LLM.

### 4.9 CI/CD and Kubernetes (`.github/`, `Jenkinsfile`, `k8s/deployment.yaml`)
- GitHub Actions and Jenkins run the tests. The k8s file runs 2 replicas with a `/health` readiness probe and CPU/memory limits.
- **Honest limit:** the k8s file only deploys the API image; the bot and Chroma are not in it yet.

### 4.10 Evals and tests
- **Tests (21, pytest):** do the pieces behave? Run: `.\.venv\Scripts\python.exe -m pytest -q`.
- **Evals:** how good is the quality? `evals/eval_wer.py`, `eval_intent.py`, `eval_retrieval.py`, `run_evals.py`.
- **Difference to say:** tests protect against breaking things; evals measure how good it is.

---

## 5. Numbers you must be able to quote

| Fact | Value |
|---|---|
| Python code | 862 lines, 26 files (app 447, evals 155, tests 260) |
| Tests | 21 passing |
| Whisper WER, `base` | 0.0% clean, 3.0% noisy |
| Whisper WER, `tiny` | 1.5% clean, 13.6% noisy |
| Intent accuracy | TF-IDF 70.8%, MiniLM 100%, DistilBERT 97.2% +/- 2.0% (24 test examples) |
| Retrieval hit@1 | TF-IDF 85%, Chroma 100% (13 questions) |
| Chroma distance | FAQ questions <= 1.28, off-topic >= 1.72, cut-off 1.5 |
| FAQ size | 6 entries |

---

## 6. How to make it better, faster, and use even less Claude/agent

Think in this order: **measure -> avoid the LLM -> make the LLM cheaper -> make local faster.**

### 6.1 Already done
- Whisper, intent and Chroma run locally in Docker.
- FAQ-first routing: the LLM is only a fallback.
- A local LLM option (Ollama) so even the fallback can stay on the PC.
- Distance cut-off so weak matches do not reach the user as wrong answers.

### 6.2 Next steps, biggest impact first
1. **Measure the local-answer rate.** Log one line per message: `answered_by = faq | llm | human`. You cannot optimise what you do not count. Target: report "X% of messages needed no LLM".
2. **Grow and clean the FAQ.** Every question the LLM had to answer is a missing FAQ entry. Review the "llm/human" log weekly and add entries. This is the single best way to lower LLM use.
3. **Cache answers.** Normalise the question (lowercase, trim) and remember the reply for repeats. Zero cost for repeated questions.
4. **Use intent to shortcut.** Greetings ("good morning") and "talk to an agent" can get fixed local replies by intent, without search or LLM.
5. **Persist Chroma and re-embed only on change.** Today the collection is rebuilt with `upsert` at start. Hash the FAQ file and skip the work when nothing changed.
6. **Right-size Whisper.** `tiny` is fastest but weak in noise; `base` is much better. Try `base` with `int8`, and measure latency. If you have an NVIDIA GPU, use CUDA and `float16`.
7. **Calibrate the cut-off on more data.** 13 + 6 questions is small. Collect 100+ real questions and re-tune 1.5 and the top-k.
8. **Cheaper LLM when needed.** Smaller local model (3B), shorter system prompt, `max_tokens` already 300. Keep the tool-use step count low.
9. **Better intent model.** MiniLM embeddings + logistic regression reached 100% and runs locally. Swap it in once you have a larger labelled set.
10. **Add text-to-speech and a noise-suppression model** (both appear in the job posting) so the bot can answer with voice and handle noisy calls.
11. **Operations:** health checks for `bot` and `chroma` in compose, resource limits per container, and put the bot and Chroma in the k8s manifests.

### 6.3 The rule of thumb to say in an interview
> "Cheapest first: rules and cache, then retrieval, then a small local model, and only then a large cloud model. Each step must be measured, so I log which layer answered."

---

## 7. Honest limitations (say these before they ask)
- Test data is small and partly synthetic: 10 TTS clips, 24 intent examples, 13 retrieval questions. Results show direction, not production accuracy.
- I have not tested a real Telegram voice note end to end, and I have not run the local Ollama model.
- TF-IDF intent is the weakest part (70.8%).
- No text-to-speech and no ML noise suppression yet.
- Replies are FAQ text, not conversational; the LLM fallback is off by default.

---

## 8. Likely questions and short answers

**Why not send everything to an LLM?** Cost, latency, privacy, and hallucinations. A FAQ lookup is cheaper, faster and grounded.

**What is RAG and why use it?** The model (or the code) answers from retrieved facts instead of memory, so answers stay accurate and updatable by editing the FAQ.

**Why Chroma and not TF-IDF?** Meaning vs words: 100% vs 85% on paraphrases. And Chroma gives a distance, which I use as a confidence signal.

**How do you know the cut-off 1.5 is right?** I measured both groups: in-scope at most 1.28, off-topic at least 1.72, and picked a value in the gap. With more data I would re-tune it.

**What is async and why here?** Non-blocking code. Whisper runs in a thread, so one slow transcription does not freeze the API.

**What happens if the LLM fails?** The code catches the error and falls back to the FAQ reply.

**How do you test it?** Unit tests with mocks (even the Telegram API is mocked), plus evals that measure WER, intent accuracy and retrieval.

**How would you scale it?** More API replicas (k8s), Chroma on a persistent volume or replaced with Qdrant, a queue between the bot and Whisper, GPU for STT.

**How do you keep secrets safe?** `.env` is git-ignored and excluded from images; tokens are never committed; leaked ones are revoked.

**What is an agent?** An LLM that can call tools in a loop. Mine has one tool, `search_faq`, and a 4-step cap.

---

## 9. A 7-day learning plan (do, do not just read)

| Day | Do this | You should be able to say |
|---|---|---|
| 1 | Read sections 1-3. Run `docker compose ps` and call `/health` and `/docs`. | The full flow without notes. |
| 2 | Read `app/stt.py`, `app/intent.py`. Run `evals/eval_intent.py`. Change a test sentence. | What Whisper and TF-IDF do, and what 70.8% means. |
| 3 | Read `app/rag.py`. Run `evals/eval_retrieval.py`. Ask an off-topic question to the bot. | Embeddings, distance, and why 1.5. |
| 4 | Read `app/agent.py`. Set `LLM_ROUTING=always` and back. | What an agent is and why FAQ-first saves tokens. |
| 5 | Read `app/channels/telegram.py`. Send the bot a voice note. | Polling vs webhook, and the message path. |
| 6 | Read `Dockerfile` and `docker-compose.yml`. Stop and restart one service. | Why three containers and one image base. |
| 7 | Do section 6.2 step 1 (add the `answered_by` log). Explain the project aloud, timed: 30 s, then 2 min. | The optimisation story with your own numbers. |

## 10. Glossary
- **STT**: speech-to-text. **WER**: word error rate. **TTS**: text-to-speech.
- **Intent**: the category of what the customer wants.
- **Embedding**: a list of numbers representing meaning.
- **Vector DB**: a database that finds the nearest embeddings.
- **RAG**: retrieve facts, then answer from them.
- **Agent**: an LLM that calls tools in a loop.
- **Token**: a chunk of text an LLM reads or writes; cloud LLMs bill per token.
- **Long polling**: the bot asks Telegram "anything new?" and waits up to 50 s for an answer.
- **Container / image**: a packaged program and the recipe it is built from.
