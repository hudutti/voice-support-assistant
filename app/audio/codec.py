"""Audio format conversion with PyAV (installed with faster-whisper)."""
import io

import av


def wav_to_ogg_opus(wav: bytes, rate: int = 16000) -> bytes:
    """Encode WAV bytes as OGG/Opus mono - the format Telegram voice messages use."""
    src = av.open(io.BytesIO(wav))
    out = io.BytesIO()
    dst = av.open(out, "w", format="ogg")
    stream = dst.add_stream("libopus", rate=rate)
    stream.layout = "mono"
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    for frame in src.decode(audio=0):
        for f in resampler.resample(frame):
            dst.mux(stream.encode(f))
    for f in resampler.resample(None):
        dst.mux(stream.encode(f))
    dst.mux(stream.encode(None))
    dst.close()
    src.close()
    return out.getvalue()
