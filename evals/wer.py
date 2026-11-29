"""Word error rate (WER) of the Whisper STT on synthetic speech, with and without noise.

Conditions: clean | noisy (white noise at --snr dB) | noisy + band-pass filter.
Usage: python evals/wer.py [--snr 5]
"""
import argparse
import asyncio
import io
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import stt  # noqa: E402
from app.audio.dsp import bandpass  # noqa: E402
from app.config import settings  # noqa: E402

DIR = ROOT / "data" / "samples" / "wer"
NORM = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.Strip(),
                      jiwer.RemoveMultipleSpaces()])


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    power = np.mean(x**2)
    noise = rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), x.shape)
    return x + noise


def to_wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, np.clip(x, -32768, 32767).astype(np.int16))
    return buf.getvalue()


async def evaluate(snr: float) -> dict[str, float]:
    refs = json.loads((DIR / "refs.json").read_text())
    hyps = {"clean": [], "noisy": [], "noisy+bandpass": []}
    order = list(refs)
    for key in order:
        sr, x = wavfile.read(DIR / f"{key}.wav")
        x = x.astype(np.float64)
        noisy = add_noise(x, snr)
        variants = {"clean": x, "noisy": noisy, "noisy+bandpass": bandpass(noisy, sr)}
        for name, sig in variants.items():
            hyps[name].append(await stt.transcribe(to_wav_bytes(sig, sr)))
    reference = [NORM(refs[k]) for k in order]
    return {name: jiwer.wer(reference, [NORM(h) for h in hs]) for name, hs in hyps.items()}, hyps, order, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=5.0)
    args = ap.parse_args()
    settings.stt_provider = "whisper"
    scores, hyps, order, refs = asyncio.run(evaluate(args.snr))
    for name, hs in hyps.items():
        print(f"\n[{name}]")
        for k, h in zip(order, hs):
            print(f"  ref: {refs[k]}\n  hyp: {h}")
    print(f"\nWER at SNR={args.snr} dB (lower is better)")
    for name, w in scores.items():
        print(f"  {name:16s} {w:.1%}")


if __name__ == "__main__":
    main()
