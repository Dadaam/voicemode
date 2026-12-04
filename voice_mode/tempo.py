"""Streaming tempo change for 16-bit mono PCM, pitch unchanged (WSOLA).

Qwen3-TTS on mlx-audio ignores the OpenAI ``speed`` field, so VoiceMode
time-stretches the streamed PCM itself. WSOLA (waveform-similarity
overlap-add) keeps the voice's pitch, unlike resampling, and works chunk by
chunk, so streaming latency grows by only about one frame (~40 ms at 24 kHz).
"""
from __future__ import annotations

from typing import AsyncIterator

import numpy as np


class WsolaStretcher:
    """Change speech tempo by ``speed`` (1.15 = 15% faster) on a PCM stream."""

    def __init__(self, speed: float, frame: int = 1024, tolerance: int = 256):
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = float(speed)
        self.n = frame
        self.hs = frame // 2                      # synthesis hop
        self.ha = self.hs * self.speed            # analysis hop
        self.tol = tolerance
        # Periodic Hann: overlapping windows at hop n/2 sum to exactly 1.
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)
        self.buf = np.zeros(0, dtype=np.float64)  # unconsumed input
        self.base = 0                             # absolute index of buf[0]
        self.k = 0                                # output frame count
        self.prev = None                          # absolute start of last frame
        self.acc = np.zeros(frame, dtype=np.float64)
        self._carry = b""                         # odd byte between chunks
        self._in_total = 0
        self._out_total = 0

    def _frames(self) -> list:
        out = []
        n, hs, tol = self.n, self.hs, self.tol
        while True:
            p = int(round(self.k * self.ha))
            end = p + tol + n
            if self.prev is not None:
                end = max(end, self.prev + hs + n)
            if end > self.base + len(self.buf):
                break
            if self.prev is None:
                best = p
            else:
                # Pick the input frame near p that best continues the last one.
                target = self.buf[self.prev + hs - self.base:self.prev + hs + n - self.base]
                lo = max(p - tol, self.base)
                seg = self.buf[lo - self.base:p + tol + n - self.base]
                corr = np.correlate(seg, target, mode="valid")
                best = lo + int(np.argmax(corr)) if len(corr) else p
            frame = self.buf[best - self.base:best - self.base + n]
            self.acc += frame * self.win
            out.append(self.acc[:hs].copy())
            self.acc = np.concatenate([self.acc[hs:], np.zeros(hs)])
            self.prev = best
            self.k += 1
            # Drop input no future frame can reach.
            keep_from = min(int(round(self.k * self.ha)) - tol, self.prev + hs)
            drop = max(0, keep_from - self.base)
            if drop:
                self.buf = self.buf[drop:]
                self.base += drop
        return out

    def _to_bytes(self, parts: list) -> bytes:
        if not parts:
            return b""
        y = np.concatenate(parts)
        self._out_total += len(y)
        return np.clip(np.round(y), -32768, 32767).astype(np.int16).tobytes()

    def process(self, chunk: bytes) -> bytes:
        """Feed raw int16 PCM bytes; return the stretched bytes ready so far."""
        data = self._carry + chunk
        if len(data) % 2:
            self._carry, data = data[-1:], data[:-1]
        else:
            self._carry = b""
        x = np.frombuffer(data, dtype=np.int16).astype(np.float64)
        self._in_total += len(x)
        self.buf = np.concatenate([self.buf, x])
        return self._to_bytes(self._frames())

    def flush(self) -> bytes:
        """Emit the tail once the input stream has ended."""
        target = int(round(self._in_total / self.speed))
        self.buf = np.concatenate([self.buf, np.zeros(self.n + 2 * self.tol + self.hs)])
        parts = self._frames()
        parts.append(self.acc[:self.hs].copy())
        y = np.concatenate(parts) if parts else np.zeros(0)
        remaining = max(0, target - self._out_total)
        return self._to_bytes([y[:remaining]])


async def stretch_stream(chunks: AsyncIterator[bytes], speed: float) -> AsyncIterator[bytes]:
    """Wrap an async iterator of PCM chunks, changing tempo by ``speed``."""
    stretcher = WsolaStretcher(speed)
    async for chunk in chunks:
        out = stretcher.process(chunk)
        if out:
            yield out
    tail = stretcher.flush()
    if tail:
        yield tail
