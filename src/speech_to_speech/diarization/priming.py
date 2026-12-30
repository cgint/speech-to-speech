"""Enroll known voices using speaker-slot votes from a streaming audio prefix."""

from __future__ import annotations

import json
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .streaming import StreamingDiarizer


class PrimeError(ValueError):
    """An enrollment clip or its speaker assignment is invalid."""


@dataclass(frozen=True)
class PrimeClip:
    name: str
    path: Path
    samples: np.ndarray
    sample_rate: int = 16000


@dataclass(frozen=True)
class PrimeAssessment:
    active_s: float
    active_rms_db: float
    clip_pct: float
    marginal: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class PrimeResult:
    slot_to_name: dict[int, str]
    prefix_samples: int
    skip_frames: int
    assessments: dict[str, PrimeAssessment]


def read_prime_wav(path: str | Path, expected_sr: int = 16000) -> np.ndarray:
    expected_format = f"{expected_sr} Hz mono 16-bit PCM WAV"
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
                expected_sr,
                1,
                2,
                "NONE",
            ):
                raise PrimeError(f"{path}: expected {expected_format}")
            frame_count = wav.getnframes()
            data = wav.readframes(frame_count)
            if len(data) != frame_count * 2:
                raise PrimeError(f"{path}: truncated PCM data")
    except (OSError, EOFError, wave.Error) as exc:
        raise PrimeError(f"{path}: could not read {expected_format}") from exc
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def load_prime_clips(specs: Sequence[str] = (), prime_dir: str | Path | None = None) -> list[PrimeClip]:
    entries = []
    for spec in specs:
        name, sep, raw_path = spec.partition("=")
        if not sep or not name.strip() or not raw_path.strip():
            raise PrimeError(f"expected NAME=clip.wav, got {spec!r}")
        entries.append((name, Path(raw_path)))

    if prime_dir is not None:
        for path in sorted(Path(prime_dir).glob("*.wav")):
            sidecar = path.with_suffix(".json")
            name = path.stem
            if sidecar.exists():
                try:
                    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise PrimeError(f"{sidecar}: invalid voice metadata") from exc
                if not isinstance(metadata, dict):
                    raise PrimeError(f"{sidecar}: expected a JSON object")
                name = metadata.get("name", name)
                if not isinstance(name, str) or not name.strip():
                    raise PrimeError(f"{sidecar}: expected a nonempty voice name")
            entries.append((name, path))

    names: set[str] = set()
    clips = []
    for name, path in entries:
        if name in names:
            raise PrimeError(f"duplicate voice name: {name!r}")
        names.add(name)
        clips.append(PrimeClip(name, path, read_prime_wav(path)))
    return clips


def assess_prime_clip(samples: np.ndarray, sr: int = 16000) -> PrimeAssessment:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim != 1 or not np.isfinite(audio).all() or sr <= 0:
        raise PrimeError("expected finite mono samples and a positive sample rate")
    frame_size = 320
    frame_count = len(audio) // frame_size
    if not frame_count:
        raise PrimeError("need at least 5.0 s of active speech")
    frames = audio[: frame_count * frame_size].reshape(-1, frame_size)
    power = np.mean(frames**2, axis=1)
    levels = 10.0 * np.log10(np.maximum(power, 1e-18))
    active_power = power[levels > np.percentile(levels, 95) - 30.0]
    active_s = len(active_power) * frame_size / sr
    if active_s < 5.0:
        raise PrimeError(f"only {active_s:.2f} s of active speech; need at least 5.0 s")
    active_rms_db = float(10.0 * np.log10(max(float(active_power.mean()), 1e-18)))
    if not -40.0 <= active_rms_db <= -10.0:
        raise PrimeError(f"active RMS {active_rms_db:.2f} dBFS is outside [-40, -10] dBFS")
    clip_pct = float(np.mean(np.abs(audio) >= 0.99) * 100.0)
    if clip_pct > 0.5:
        raise PrimeError(f"clipping affects {clip_pct:.2f}% of samples; maximum is 0.5%")
    marginal = active_s < 10.0
    warnings = (f"{active_s:.2f} s of active speech is marginal; aim for at least 10 s",) if marginal else ()
    return PrimeAssessment(active_s, active_rms_db, clip_pct, marginal, warnings)


def prime_diarizer(
    diarizer: StreamingDiarizer,
    clips: Sequence[PrimeClip],
    gap_s: float = 1.0,
    trail_s: float = 2.0,
    align_frames: bool = True,
    validate: bool = True,
) -> PrimeResult:
    if not clips:
        return PrimeResult({}, 0, 0, {})
    if any(not isfinite(seconds) or seconds < 0 for seconds in (gap_s, trail_s)):
        raise PrimeError("priming gap and trailing silence must be finite and nonnegative")
    sr = diarizer.sample_rate
    frame_samples = round(diarizer.frame_s * sr)
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    parts: list[np.ndarray] = []
    spans: dict[str, tuple[int, int]] = {}
    assessments: dict[str, PrimeAssessment] = {}
    cursor = 0
    for clip in clips:
        if not clip.name.strip() or clip.name in spans:
            raise PrimeError(f"empty or duplicate voice name: {clip.name!r}")
        if clip.sample_rate != sr:
            raise PrimeError(f"{clip.name}: expected {sr} Hz audio, got {clip.sample_rate} Hz")
        audio = np.asarray(clip.samples, dtype=np.float32)
        if audio.ndim != 1:
            raise PrimeError(f"{clip.name}: expected one-dimensional mono audio")
        if validate:
            try:
                assessments[clip.name] = assess_prime_clip(audio, sr)
            except PrimeError as exc:
                raise PrimeError(f"{clip.name}: {exc}") from exc
        if parts:
            parts.append(gap)
            cursor += len(gap)
        spans[clip.name] = (cursor, cursor + len(audio))
        parts.append(audio)
        cursor += len(audio)

    trail = int(trail_s * sr)
    if align_frames:
        trail += (-(cursor + trail)) % frame_samples
    parts.append(np.zeros(trail, dtype=np.float32))
    prefix = np.concatenate(parts)
    try:
        scores = diarizer._score_prime_prefix(prefix)
    except ValueError as exc:
        raise PrimeError(str(exc)) from exc

    slot_to_name: dict[int, str] = {}
    try:
        for name, (start, end) in spans.items():
            frames = scores[start // frame_samples : (end + frame_samples - 1) // frame_samples]
            active = frames[frames.max(axis=1) > 0.5] if len(frames) else frames
            if len(active) * frame_samples / sr < 3.0:
                raise PrimeError(f"{name}: no winning slot with at least 3.0 s of active frames")
            votes = np.bincount(active.argmax(axis=1))
            slot = int(votes.argmax())
            if votes[slot] / len(active) < 0.9:
                raise PrimeError(f"{name}: no winning slot with at least 90% of active-frame votes")
            if slot in slot_to_name:
                raise PrimeError(f"slot collision: {slot_to_name[slot]!r} and {name!r} both matched slot {slot}")
            slot_to_name[slot] = name
    except PrimeError:
        diarizer.reset()
        raise

    skip_frames = len(prefix) // frame_samples
    diarizer.set_prime_offset(len(prefix), skip_frames, slot_to_name)
    return PrimeResult(slot_to_name, len(prefix), skip_frames, assessments)
