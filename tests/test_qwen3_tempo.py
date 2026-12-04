"""Local tempo change for Qwen3-TTS streams (mlx-audio ignores `speed`)."""
import asyncio

import numpy as np
import pytest

from voice_mode import config
from voice_mode.core import _qwen3_extra_body
from voice_mode.streaming import _qwen3_tempo
from voice_mode.tempo import WsolaStretcher, stretch_stream

QWEN = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
SR = 24000


def _tone(seconds=3.0, hz=220.0):
    t = np.arange(int(SR * seconds)) / SR
    return (8000 * np.sin(2 * np.pi * hz * t)).astype(np.int16).tobytes()


def _run(speed, data, chunk=4097):
    st = WsolaStretcher(speed)
    out = b"".join(st.process(data[i:i + chunk]) for i in range(0, len(data), chunk))
    return out + st.flush()


@pytest.mark.parametrize("speed", [0.9, 1.15, 1.3])
def test_duration_scales_by_speed(speed):
    data = _tone()
    out = _run(speed, data)
    assert len(out) % 2 == 0
    assert len(out) / 2 == pytest.approx(len(data) / 2 / speed, rel=0.01)


def test_pitch_is_kept():
    out = np.frombuffer(_run(1.15, _tone()), dtype=np.int16).astype(float)
    mid = out[SR // 2:SR // 2 + SR]  # one second from the middle
    spectrum = np.abs(np.fft.rfft(mid * np.hanning(len(mid))))
    peak_hz = np.argmax(spectrum) * SR / len(mid)
    assert peak_hz == pytest.approx(220, abs=3)


def test_odd_byte_chunks_are_carried():
    data = _tone(1.0)
    out = _run(1.15, data, chunk=1001)
    assert len(out) / 2 == pytest.approx(len(data) / 2 / 1.15, rel=0.01)


def test_stretch_stream_async():
    data = _tone(1.0)

    async def source():
        for i in range(0, len(data), 2048):
            yield data[i:i + 2048]

    async def collect():
        return b"".join([c async for c in stretch_stream(source(), 1.15)])

    out = asyncio.run(collect())
    assert len(out) / 2 == pytest.approx(len(data) / 2 / 1.15, rel=0.01)


def test_tempo_only_for_qwen_with_speed():
    assert _qwen3_tempo({"model": QWEN, "speed": 1.15}) == 1.15
    assert _qwen3_tempo({"model": QWEN, "speed": 1.0}) is None
    assert _qwen3_tempo({"model": QWEN}) is None
    assert _qwen3_tempo({"model": "mlx-community/Kokoro-82M-bf16", "speed": 1.15}) is None


def test_default_instruct_from_config(monkeypatch):
    monkeypatch.setattr(config, "TTS_INSTRUCT", "Voix grave et posée")
    assert _qwen3_extra_body(QWEN)["instruct"] == "Voix grave et posée"
    assert _qwen3_extra_body(QWEN, instructions="Joyeuse")["instruct"] == "Joyeuse"
