import numpy as np
import pytest

pytest.importorskip("jiwer")
from evals.wer import add_noise  # noqa: E402


def test_add_noise_hits_requested_snr():
    x = np.sin(np.linspace(0, 200, 40000)) * 1000
    noise = add_noise(x, snr_db=10) - x
    snr = 10 * np.log10(np.mean(x**2) / np.mean(noise**2))
    assert abs(snr - 10) < 0.5
