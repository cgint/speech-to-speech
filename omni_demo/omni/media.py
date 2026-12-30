"""Bounded capture buffers for native one-second duplex units."""

import base64
import time
from collections.abc import Callable
from io import BytesIO

import numpy as np
import soxr
from PIL import Image

DEFAULT_VIDEO_FRAME_TTL = 5.0


class AudioBuffer:
    def __init__(self, rate: int):
        self.rate = rate
        self._pcm = bytearray()

    def append(self, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise ValueError("Expected mono PCM16")
        # A burst during startup must not build an unbounded playback delay.
        limit = self.rate * 2 * 3
        self._pcm.extend(pcm[-limit:])
        if len(self._pcm) > limit:
            del self._pcm[:-limit]

    def take(self) -> bytes:
        size = self.rate * 2
        unit = self._pcm[:size]
        del self._pcm[:size]
        if not unit:
            return bytes(64000)
        samples = np.frombuffer(unit, dtype="<i2").astype(np.float32) / 32768
        audio = soxr.resample(samples, self.rate, 16000).astype("<f4", copy=False)
        return audio.tobytes().ljust(64000, b"\0")

    def clear(self) -> None:
        self._pcm.clear()


def pcm16(audio: bytes) -> bytes:
    samples = np.frombuffer(audio, dtype="<f4")
    return np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()


class VideoBuffer:
    def __init__(self, ttl: float | None = None, *, clock: Callable[[], float] = time.monotonic):
        effective_ttl = DEFAULT_VIDEO_FRAME_TTL if ttl is None else ttl
        if effective_ttl <= 0:
            raise ValueError("Video frame TTL must be positive")
        self.ttl = effective_ttl
        self._clock = clock
        self._latest: str | None = None
        self._updated_at: float | None = None

    @property
    def ready(self) -> bool:
        return self._latest is not None and not self.stale

    @property
    def stale(self) -> bool:
        if self._latest is None or self._updated_at is None:
            return False
        return (self._clock() - self._updated_at) > self.ttl

    def update(self, jpeg: str) -> None:
        if not isinstance(jpeg, str) or len(jpeg) > 2_000_000:
            raise ValueError("Expected a base64 JPEG under 2 MB")
        try:
            raw = base64.b64decode(jpeg, validate=True)
            with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
                if image.width * image.height > 8_294_400 or not raw.endswith(b"\xff\xd9"):
                    raise ValueError("Invalid or oversized JPEG")
                image.verify()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid JPEG") from exc
        self._latest = jpeg
        self._updated_at = self._clock()

    def frames(self, mode: str) -> list[str]:
        if mode == "audio":
            return []
        if not self._latest:
            raise ValueError("Omni video requires an authorized JPEG frame")
        if self.stale:
            raise ValueError("Omni video frame is stale")
        return [self._latest]


VideoFrameBuffer = VideoBuffer
