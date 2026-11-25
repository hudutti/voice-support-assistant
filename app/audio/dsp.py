"""Basic signal processing: spectrogram, band-pass filter, simple fingerprint."""
import numpy as np
from scipy import signal


def spectrogram(x: np.ndarray, sr: int, nperseg: int = 512):
    f, t, s = signal.spectrogram(x, fs=sr, nperseg=nperseg)
    return f, t, 10 * np.log10(s + 1e-10)


def bandpass(x: np.ndarray, sr: int, low: float = 300, high: float = 3400) -> np.ndarray:
    """Telephone-band filter; removes rumble and hiss outside speech range."""
    sos = signal.butter(4, [low, high], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, x)


def fingerprint(x: np.ndarray, sr: int, top_n: int = 3) -> list[tuple[int, int]]:
    """Toy fingerprint: strongest frequency bins per time frame (landmark-style)."""
    f, _, s = signal.spectrogram(x, fs=sr, nperseg=512)
    peaks = np.argsort(s, axis=0)[-top_n:, :]
    return [(int(f[p]), i) for i in range(peaks.shape[1]) for p in peaks[:, i]]
