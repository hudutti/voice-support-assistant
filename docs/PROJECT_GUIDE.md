# Voice Support Assistant: the complete study guide

Goal: after reading this you can explain every part of the project, defend every choice, and answer
"how would you improve / optimise it?" without notes.

Rule for yourself: never quote a number or a claim you cannot trace to a file or a command in this guide.
The numbers below come from the README and from commands you can re-run.

---

## 1. The 30-second explanation (memorise this)

> "A customer sends a voice message, on Telegram or through a REST API. My service turns the speech into text
> with Whisper, classifies the intent with a small scikit-learn model, and looks the answer up with tools:
> a Chroma vector database over an FAQ, and an order-status lookup. Only when those local tools cannot answer
> does it call an LLM, and that LLM can be a local model. Everything runs in Docker on my own PC, so almost no
> cloud or Claude tokens are used."

## 2. The 2-minute explanation (the same story with the "why")

1. **Problem:** support teams get voice messages and repeat the same answers.
2. **Input:** a Telegram bot (text or voice note) or `POST /v1/voice` (audio file).
3. **Speech to text:** faster-whisper (`tiny`) on the CPU, in a worker thread so the server never blocks.
4. **Intent:** TF-IDF + logistic regression: billing, shipping, technical or other. Tiny, instant, explainable.
5. **Agent with tools:** a loop (max 4 steps) that calls `search_faq` (RAG) or `check_order_status`.
6. **Local first:** the deterministic local planner runs the tools first. If it finds an answer, that is the reply and no LLM is called. If not, the configured LLM (Ollama local, or Claude) gets the question.
7. **Reply:** text, plus optionally a spoken reply (Hugging Face MMS-TTS) as an OGG/Opus voice note on Telegram.
8. **Proof:** evals measure each stage and 50 tests protect the code. The README states honestly where the data is too small to trust.

---

## 3. The flow, step by step

```
Telegram message / POST /v1/voice
   |
   v
[bot container] app/telegram_bot.py      <- long polling; in Docker it calls the API over HTTP (API_URL)
   |
   v
[api container] app/routers/v1.py
   |  voice? -> app/stt.py (Whisper)                    LOCAL (CPU)
   |  -> app/intent.py (scikit-learn)                   LOCAL
   |  -> app/services.generate_reply()
   |        |
   |        +-- LOCAL FIRST: run_agent(text, StubLLM)   tools: search_faq (Chroma) | check_order_status
   |        |       answer found?  YES -> reply, 0 LLM tokens
   |        |                      NO  -> run_agent(text) with the configured LLM
   |        |                              stub -> polite "I don't have information on that"
   |        |                              ollama (local) | anthropic (cloud)
   |  -> app/tts.py (optional spoken reply)             LOCAL
   v
Reply to the customer
```

Memory trick: **"Hear, Label, Look up, Decide, Answer."**
Hear = Whisper. Label = intent. Look up = tools. Decide = local answer or LLM. Answer = text/voice.

---

## 4. Every part: what it is, why it is here, where it lives

### 4.1 FastAPI service (`app/main.py`, `app/routers/v1.py`)
- `GET /health` alive; `GET /health/ready` = models loaded. `POST /v1/voice` audio in, `{transcript, intent, reply}` out; `?audio_reply=true` adds a base64 WAV reply. `POST /v1/speak` text-to-speech. `/docs` = OpenAPI.
- **Why FastAPI:** async, automatic docs, Pydantic validation, and the job posting asks for it.
- **Async in one sentence:** while Whisper works in a thread, the server can still answer other requests.
- **Versioning:** the `/v1` prefix lets you change the API later without breaking clients.

### 4.2 Speech-to-text (`app/stt.py`)
- faster-whisper `tiny`, CPU. `STT_PROVIDER=stub` returns a fixed sentence (used by tests/CI).
- **WER** = word error rate = (substitutions + deletions + insertions) / reference words.
- **Numbers (README, 6 synthetic Windows-TTS sentences):**

| SNR | clean | noisy | noisy + band-pass |
|---|---|---|---|
| 20 dB | 0.0% | 2.4% | 2.4% |
| 10 dB | 0.0% | 2.4% | 2.4% |
| 5 dB | 0.0% | 2.4% | 11.9% |
| 0 dB | 0.0% | 16.7% | 14.3% |

- **Say it honestly:** "With 6 sentences, one wrong word is about 2.4 points, so the filter's effect is within noise. It helped at 0 dB and hurt at 5 dB. It shows the method, not real-world accuracy."

### 4.3 Audio processing (`app/audio/dsp.py`, notebook 01)
- Spectrogram (time-frequency picture), 300-3400 Hz telephone-band filter, a toy audio fingerprint.
- Fingerprint robustness from the notebook: identical audio matches 100%, 34% at 5 dB noise, 5% for a different recording.
- **Honest limit:** noise suppression is only a filter; the fingerprint is a toy, not landmark-based.

### 4.4 Intent classifier (`app/intent.py`, `app/intent_hf.py`, `data/intents.csv`)
- TF-IDF + logistic regression, trained at startup. DistilBERT fine-tuning exists for comparison only (not used by the API).
- **Numbers (3-fold cross-validation, 27 unique sentences):** logistic regression, linear SVM and naive Bayes all 77.8% (majority baseline 33.3%); fine-tuned DistilBERT 74.1%.
- **Say it honestly:** "27 sentences is too few to rank the models, the gap is a few sentences of noise. It demonstrates the method."
- **Smoke-test warning:** some eval sentences also appear in the training data, so `run_evals.py` (4/4) is optimistic.

### 4.5 FAQ retrieval / RAG (`app/rag.py`, `app/vectorstore.py`, `data/faq/faq.md`)
- **RAG** = fetch the relevant facts first, then answer from them.
- **Embedding** = text turned into numbers so similar meanings sit close together. Chroma uses a MiniLM model locally.
- `RAG_BACKEND=tfidf` (default, no downloads) or `chroma` (persistent, cosine similarity, entries keyed by a hash so editing the FAQ updates the index).
- **Confidence cut-off:** Chroma keeps matches with similarity >= 0.25; TF-IDF keeps scores >= 0.05. Below that the tool says "No FAQ entry found".
- **Numbers (10 paraphrased questions, 8 FAQ entries):** TF-IDF top-1 3/10 = 30%, Chroma 9/10 = 90%. The miss: "can I talk to someone on the weekend" (the FAQ lists weekday hours only).
- **Say it honestly:** the set is small and written once without tuning; TF-IDF fails when the question shares no words with the FAQ ("money back", "reach a person").
- **Alternatives:** FAISS (library), Qdrant (production), pgvector (if you already run Postgres).

### 4.6 The agent and tools (`app/agent.py`, `app/tools.py`)
- **Agent** = an LLM (or planner) that can call tools in a loop. Capped at 4 steps; bad arguments and unknown tools return an error string instead of crashing.
- Messages use the **Anthropic block format** (`text`, `tool_use`, `tool_result`), so the same loop serves the stub, Claude and Ollama (`OllamaLLM` converts to and from OpenAI format).
- **`StubLLM`** is a deterministic rule-based planner: an order number means `check_order_status`, anything else means `search_faq`. It is the "local brain".
- **Providers:** `stub` (default), `ollama` (local), `anthropic` (cloud; implemented but not yet tested against the live API, as the README says).

### 4.7 Local-first routing (`app/services.py`, `LLM_ROUTING`)
- `LLM_ROUTING=fallback` (default): when a real LLM is configured, the local planner runs first. Only if it returns the "not found" message does the real LLM run.
- `LLM_ROUTING=always`: the LLM handles every message (old behaviour).
- With `LLM_PROVIDER=stub` there is no LLM at all.
- **Tests:** `tests/test_local_first_routing.py` proves FAQ and order questions make zero LLM calls and unanswerable ones make one.

### 4.8 Telegram channel (`app/telegram_bot.py`)
- Long polling over HTTPS: no public URL, no webhook.
- Voice note in, text answer out, plus a spoken OGG/Opus reply (`TELEGRAM_VOICE_REPLIES`). Rejects voice notes over 60 s or 5 MB. `TELEGRAM_ALLOWED_CHATS` limits who may use it.
- In Docker the bot is a thin client calling the API (`API_URL`); without `API_URL` it runs the models itself.
- The token is never logged, because Telegram URLs contain it. Keep it in `.env` (git-ignored). If it ever leaks, revoke it in @BotFather.

### 4.9 Docker (`Dockerfile`, `docker-compose.yml`)
- **Services:** `chroma` (vector DB server, volume), `api` (the `full` image, about 2.8 GB: Whisper + TTS + Chroma client), `bot` (profile `telegram`), optional `ollama` + `ollama-pull` (profile `local-llm`).
- `/health/ready` becomes 200 when models are loaded; the bot waits for the API to be healthy.
- **Commands:**
  - `docker compose up --build -d` chroma + api
  - `docker compose --profile telegram up -d bot` add the bot
  - `docker compose --profile local-llm up -d` add the local LLM, then set `LLM_PROVIDER=ollama`
  - `docker compose logs -f bot` follow the bot; `docker compose down` stop (volumes keep models and the index)
- **Measured (README, CPU laptop):** voice note with text reply ~2.3 s, with spoken reply ~7 s, text question ~0.7 s, cold start ~90 s.

### 4.10 CI/CD and Kubernetes (`.github/`, `Jenkinsfile`, `k8s/deployment.yaml`)
- GitHub Actions and Jenkins run tests and build the small `base` image. The k8s manifest has 2 replicas, a readiness probe and resource limits. **It has not been applied to a live cluster**, and it covers only the API.

### 4.11 Evals and tests
- **Tests (50, pytest):** do the pieces behave? Run `.\.venv\Scripts\python.exe -m pytest -q`.
- **Evals:** how good is the quality? `evals/run_evals.py`, `wer.py`, `retrieval_eval.py`, `intent_cv.py`.
- **Difference to say:** tests protect against breaking things; evals measure how good it is.

---

## 5. Numbers you must be able to quote

| Fact | Value |
|---|---|
| Python code | about 1,800 lines in 38 files (app 847, evals 174, tests 579, scripts 205) |
| Tests | 50 passing |
| Whisper `tiny`, WER | 0.0% clean; 2.4% at 20/10/5 dB noise; 16.7% at 0 dB (6 sentences) |
| Intent (3-fold CV, 27 sentences) | 77.8% classic models, 74.1% DistilBERT, 33.3% baseline |
| Retrieval top-1 (10 questions) | TF-IDF 30%, Chroma 90% |
| Latency (CPU laptop) | text 0.7 s, voice 2.3 s, voice + spoken reply 7 s |
| API image | about 2.8 GB |

---

## 6. How to make it better, faster, and use even less Claude/agent

Think in this order: **measure -> avoid the LLM -> make the LLM cheaper -> make local faster.**

### 6.1 Already done
- Whisper, intent, Chroma and TTS run locally in Docker.
- Local-first routing: the LLM is only a fallback (`LLM_ROUTING=fallback`).
- A local LLM option (Ollama), so even the fallback can stay on the PC.
- Confidence cut-offs so weak matches are not returned as answers.

### 6.2 Next steps, biggest impact first
1. **Measure the local-answer rate.** Log one line per message: `answered_by = local | llm`. You cannot optimise what you do not count.
2. **Grow the FAQ.** Every question the LLM had to answer is a missing FAQ entry. Review the `llm` log and add entries. The FAQ has only 8 entries today, so this is the biggest lever.
3. **Cache answers.** Normalise the question and remember the reply; repeats cost nothing.
4. **Use intent to shortcut.** Greetings and "talk to an agent" can get fixed local replies by intent.
5. **Calibrate the cut-offs** (0.25 Chroma, 0.05 TF-IDF) on 100+ real questions, not 10.
6. **Right-size Whisper.** `tiny` is fastest but weakest in noise; try `base` and measure latency, or use a GPU.
7. **Make the LLM cheaper when needed:** a small local model, a short system prompt, low `max_tokens` (already 300 for Ollama), fewer tool steps.
8. **Better intent model** once you have a larger labelled set; with 27 sentences nothing can be ranked yet.
9. **Gaps from the posting:** noise suppression beyond a band-pass filter, a landmark-based fingerprint, a second LLM provider tested live, the k8s manifest applied and the bot and Chroma added to it.
10. **Operations:** per-container resource limits, a health check for the bot, a second Chroma replica only if needed.

### 6.3 The rule of thumb to say in an interview
> "Cheapest first: rules and tools, then retrieval, then a small local model, and only then a cloud model. Each step must be measured, so I log which layer answered."

---

## 7. Honest limitations (say these before they ask)
- Data is small and partly synthetic: 6 TTS sentences for WER, 27 intent sentences, 10 retrieval questions, 8 FAQ entries.
- The Claude provider is implemented but not tested against the live API. The Ollama provider is unit-tested with a fake client but not run against a real local model.
- Noise suppression is only a band-pass filter.
- The Kubernetes manifest has not been applied to a cluster.
- The order lookup is a fake dictionary.

---

## 8. Likely questions and short answers

**Why not send everything to an LLM?** Cost, latency, privacy and hallucinations. A tool lookup is cheaper, faster and grounded.

**What is RAG and why use it?** Answers come from retrieved facts instead of the model's memory, so they stay accurate and you update them by editing the FAQ.

**Why Chroma and not TF-IDF?** Meaning vs words: 90% vs 30% top-1 on paraphrases.

**How do you decide the FAQ has no answer?** A similarity threshold: 0.25 for Chroma. Below it the tool returns "No FAQ entry found" and the request goes to the LLM or a polite "I don't have information".

**What is an agent?** An LLM that calls tools in a loop. Mine has two tools and a 4-step cap.

**What happens if something fails?** A bad tool call returns an error string; the step cap escalates to a human; the bot survives a bad message.

**How do you test it?** Unit tests with mocks, a simulated Telegram server, a real-model round trip, and evals with honest caveats.

**How would you scale it?** More API replicas on k8s, a queue in front of Whisper, GPU speech models, Chroma on a persistent volume or Qdrant.

**How do you keep secrets safe?** `.env` is git-ignored and never in the image or logs; leaked tokens are revoked.

---

## 9. A 7-day learning plan (do, do not just read)

| Day | Do this | You should be able to say |
|---|---|---|
| 1 | Read sections 1-3. Run `docker compose ps` and open `/docs`. | The full flow without notes. |
| 2 | Read `app/stt.py`, `app/intent.py`. Run `evals/wer.py --snr 5`. | What Whisper and TF-IDF do; what the WER table means. |
| 3 | Read `app/rag.py`, `app/vectorstore.py`. Run `evals/retrieval_eval.py`. | Embeddings, similarity, the 0.25 cut-off, 30% vs 90%. |
| 4 | Read `app/agent.py`, `app/tools.py`. Run `tests/test_agent.py`. | What an agent is; the block format; the step cap. |
| 5 | Read `app/services.py` and `tests/test_local_first_routing.py`. Set `LLM_ROUTING=always` and back. | Why local-first saves tokens. |
| 6 | Read `app/telegram_bot.py`. Send the bot a voice note. | Long polling, the message path, why the token is never logged. |
| 7 | Read `Dockerfile` and `docker-compose.yml`. Add the `answered_by` log (6.2 step 1). Explain the project aloud: 30 s, then 2 min. | The optimisation story with your own numbers. |

## 10. Glossary
- **STT**: speech-to-text. **TTS**: text-to-speech. **WER**: word error rate.
- **Intent**: the category of what the customer wants.
- **Embedding**: a list of numbers representing meaning. **Vector DB**: finds the nearest embeddings.
- **RAG**: retrieve facts, then answer from them.
- **Agent**: an LLM or planner that calls tools in a loop.
- **Token**: a chunk of text an LLM reads or writes; cloud LLMs bill per token.
- **Long polling**: the bot asks Telegram "anything new?" and waits for an answer.
- **Container / image**: a packaged program and the recipe it is built from.
