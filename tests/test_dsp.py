import numpy as np

from app.audio.dsp import bandpass, fingerprint

SR = 8000


def tone(freq, secs=1.0):
    t = np.arange(int(SR * secs)) / SR
    return np.sin(2 * np.pi * freq * t)


def test_bandpass_removes_out_of_band():
    x = tone(1000) + tone(50)
    y = bandpass(x, SR)
    assert np.std(y) < np.std(x)


def test_fingerprint_stable_for_same_audio():
    x = tone(440)
    assert fingerprint(x, SR) == fingerprint(x.copy(), SR)
