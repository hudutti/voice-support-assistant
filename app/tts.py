"""Text-to-speech. TTS_PROVIDER=hf uses facebook/mms-tts-eng (VITS) from Hugging Face; stub returns silence."""
import asyncio
import io
from functools import lru_cache

import numpy as np
from scipy.io import wavfile

from app.config import settings

HF_MODEL = "facebook/mms-tts-eng"


def _to_wav(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


@lru_cache(maxsize=1)
def _model():
    from transformers import AutoTokenizer, VitsModel  # heavy imports, load lazily

    return AutoTokenizer.from_pretrained(HF_MODEL), VitsModel.from_pretrained(HF_MODEL)


def _synthesize_sync(text: str) -> bytes:
    import torch

    tok, model = _model()
    torch.manual_seed(0)  # VITS samples noise; a fixed seed makes the same text sound the same every time
    with torch.no_grad():
        wave = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
    return _to_wav(wave, model.config.sampling_rate)


async def synthesize(text: str) -> bytes:
    if settings.tts_provider == "hf":
        return await asyncio.to_thread(_synthesize_sync, text)
    return _to_wav(np.zeros(1600), 16000)  # stub: 0.1 s of silence
