"""Runs one spoken sentence through the real pipeline (TTS -> Whisper -> intent -> agent -> TTS)
and writes docs/walkthrough.html with the captured outputs.

Needs the heavy extras: pip install -r requirements-ml.txt and torch (see README).
Usage (from the project root): python scripts/capture_walkthrough.py
"""
import asyncio
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from app import agent, rag, services, stt, tts  # noqa: E402
from app.audio.dsp import spectrogram  # noqa: E402
from app.config import settings  # noqa: E402
from app.intent import train  # noqa: E402
from app.tools import run_tool  # noqa: E402

SAY = "I want a refund for my order"


async def capture() -> dict:
    settings.tts_provider = "hf"
    settings.stt_provider = "whisper"
    out: dict = {"say": SAY}

    wav = await tts.synthesize(SAY)
    sr, x = wavfile.read(io.BytesIO(wav))
    x = x.astype(float)
    x /= np.abs(x).max()
    out["audio"] = {"sr": int(sr), "seconds": round(len(x) / sr, 2), "bytes": len(wav)}
    out["envelope"] = [round(float(s.max()), 3) for s in np.array_split(np.abs(x), 90)]

    f, tt, s = spectrogram(x, sr, nperseg=512)
    rows, cols = 16, 40
    f_idx = np.array_split(np.arange(len(f)), rows)[::-1]
    t_idx = np.array_split(np.arange(len(tt)), cols)
    grid = np.array([[s[np.ix_(a, b)].mean() for b in t_idx] for a in f_idx])
    grid = (grid - grid.min()) / (grid.max() - grid.min())
    out["spec"] = [[round(float(v), 2) for v in r] for r in grid]
    out["fmax"] = int(f[-1])

    t0 = time.time()
    text = await stt.transcribe(wav)
    out["stt"] = {"text": text, "seconds": round(time.time() - t0, 1), "model": settings.whisper_model}
    clean = text.strip(". ")

    model = await asyncio.to_thread(train)
    proba = model.predict_proba([clean])[0]
    out["intent"] = {c: round(float(p), 3) for c, p in zip(model.classes_, proba)}
    out["intent_pred"] = str(model.predict([clean])[0])

    call = (await agent.StubLLM().step([{"role": "user", "content": clean}]))[0]
    out["agent"] = {"tool": call["name"], "input": call["input"],
                    "result": await run_tool(call["name"], call["input"])}
    chunks, vec, matrix = rag._index()
    scores = cosine_similarity(vec.transform([clean]), matrix)[0]
    out["retrieval"] = [{"score": round(float(scores[i]), 3), "text": chunks[i]}
                        for i in np.argsort(scores)[::-1][:4]]

    out["reply"] = (await services.generate_reply(clean, out["intent_pred"])).split("] ", 1)[1]
    t0 = time.time()
    rwav = await tts.synthesize(out["reply"])
    rs, rx = wavfile.read(io.BytesIO(rwav))
    out["reply_audio"] = {"seconds": round(len(rx) / rs, 2), "seconds_to_make": round(time.time() - t0, 1)}
    return out


if __name__ == "__main__":
    data = asyncio.run(capture())
    template = (Path(__file__).parent / "walkthrough_template.html").read_text(encoding="utf-8")
    target = ROOT / "docs" / "walkthrough.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(template.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print("wrote", target)
