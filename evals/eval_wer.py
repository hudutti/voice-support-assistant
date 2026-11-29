"""Word error rate of Whisper on evals/audio, clean vs noisy vs noisy+band-pass.

    python evals/eval_wer.py [tiny base ...]

Audio is synthetic (Windows SAPI), so absolute numbers are optimistic; the comparison
between models and between conditions is the useful part.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from jiwer import wer
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.audio.dsp import bandpass  # noqa: E402

AUDIO = Path(__file__).parent / "audio"
SNR_DB = 5
rng = np.random.default_rng(0)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", s.lower()).strip()


def add_noise(x: np.ndarray, snr_db: float) -> np.ndarray:
    power = np.mean(x**2)
    noise = rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), x.shape)
    return x + noise


def transcribe(model, audio: np.ndarray) -> str:
    segments, _ = model.transcribe(audio.astype(np.float32), beam_size=1, language="en")
    return " ".join(s.text for s in segments)


def main(models: list[str]) -> None:
    from faster_whisper import WhisperModel

    items = json.loads((AUDIO / "manifest.json").read_text())
    clips = []
    for it in items:
        sr, x = wavfile.read(AUDIO / it["file"])
        clips.append((it["text"], x.astype(np.float32) / 32768.0, sr))
    conditions = {
        "clean": lambda x, sr: x,
        f"noise {SNR_DB} dB SNR": lambda x, sr: add_noise(x, SNR_DB),
        f"noise {SNR_DB} dB + band-pass": lambda x, sr: bandpass(add_noise(x, SNR_DB), sr),
    }
    print(f"{len(clips)} clips\n")
    print(f"{'model':<8}{'condition':<26}WER")
    for name in models:
        model = WhisperModel(name, device="cpu", compute_type="int8")
        for cond, fn in conditions.items():
            refs = [norm(t) for t, _, _ in clips]
            hyps = [norm(transcribe(model, fn(x, sr))) for _, x, sr in clips]
            print(f"{name:<8}{cond:<26}{wer(refs, hyps):.1%}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["tiny", "base"])
