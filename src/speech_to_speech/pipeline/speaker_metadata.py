"""Speaker activity attached to audio/transcripts, never treated as spoken text."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future
from math import log10
from threading import Event

from pydantic import BaseModel, Field


class SpeakerInterval(BaseModel):
    speaker: int = Field(ge=0)
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class SpeakerAttribution(BaseModel):
    # Times are relative to the concatenated VAD audio sent to STT.
    intervals: list[SpeakerInterval] = Field(default_factory=list)
    complete: bool = True
    available: bool = True
    speaker_slots: tuple[int, ...] = ()
    speakers: tuple[str, ...] = ()
    is_background: bool = False
    loudness_db: float | None = None
    filled: bool = False
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None

    def durations_for_log(self) -> str:
        """Sum detected activity per speaker; simultaneous speakers count separately."""
        durations: dict[int, float] = {}
        for interval in self.intervals:
            durations[interval.speaker] = durations.get(interval.speaker, 0.0) + max(0.0, interval.end - interval.start)
        return ",".join(f"speaker_{speaker}={seconds:.3f}s" for speaker, seconds in sorted(durations.items())) or "none"

    def for_llm(self, transcript: str) -> str:
        if not transcript or not self.available or self.is_background:
            return transcript
        speakers = self.speakers or tuple(f"speaker_{slot}" for slot in sorted({i.speaker for i in self.intervals}))
        if not speakers:
            return transcript
        labels = ", ".join(speakers)
        qualifiers = []
        if len(speakers) > 1:
            qualifiers.append("words not attributed")
        if not self.complete:
            qualifiers.append("partial")
        suffix = f"; {'; '.join(qualifiers)}" if qualifiers else ""
        return f"[{labels}{suffix}] {transcript}"


class SpeakerSession:
    """Cancellation shared by immutable queued work and pending STT metadata."""

    def __init__(self) -> None:
        self.invalid = Event()


class SpeakerAttributionFuture(Future[SpeakerAttribution]):
    """A final result plus a detached scored-prefix snapshot during tail flush."""

    def __init__(self) -> None:
        super().__init__()
        self.partial: SpeakerAttribution | None = None


class PendingSpeakerAttribution:
    """Per-revision promises resolved after STT; never wait on the response path."""

    def __init__(self, parts: Iterable[tuple[Future[SpeakerAttribution], SpeakerSession, float]]):
        self.parts = tuple(parts)

    def with_prefix(self, prefix: PendingSpeakerAttribution | None, offset: float) -> PendingSpeakerAttribution:
        if prefix is None:
            return self
        return PendingSpeakerAttribution(
            (*prefix.parts, *((future, session, start + offset) for future, session, start in self.parts))
        )

    def resolve(self) -> SpeakerAttribution:
        intervals: list[SpeakerInterval] = []
        results: list[SpeakerAttribution] = []
        complete = True
        available = True
        for future, session, offset in self.parts:
            if session.invalid.is_set():
                complete = available = False
                continue
            if not future.done():
                complete = False
                if not isinstance(future, SpeakerAttributionFuture) or future.partial is None:
                    continue
                result = future.partial
            else:
                result = future.result()
            results.append(result)
            complete = complete and result.complete
            available = available and result.available
            intervals.extend(
                interval.model_copy(update={"start": interval.start + offset, "end": interval.end + offset})
                for interval in result.intervals
            )

        if len(self.parts) == 1 and results:
            return results[0].model_copy(update={"intervals": intervals, "complete": complete, "available": available})

        slots = {slot for result in results for slot in result.speaker_slots}
        names = {slot: name for result in results for slot, name in zip(result.speaker_slots, result.speakers)}
        if slots:
            slots.update(interval.speaker for interval in intervals)
        ordered_slots = tuple(sorted(slots))
        speakers = tuple(names.get(slot, f"speaker_{slot}") for slot in ordered_slots)
        # Audio timestamps stay session-relative even when STT audio is concatenated.
        start_ms = min((r.audio_start_ms for r in results if r.audio_start_ms is not None), default=None)
        end_ms = max((r.audio_end_ms for r in results if r.audio_end_ms is not None), default=None)
        levels = [
            (r.loudness_db, max(1, (r.audio_end_ms or 0) - (r.audio_start_ms or 0)))
            for r in results
            if r.loudness_db is not None
        ]
        loudness_db = None
        if len(levels) == 1:
            loudness_db = levels[0][0]
        elif levels:
            loudness_db = 10.0 * log10(sum(ms * 10 ** (db / 10) for db, ms in levels) / sum(ms for _, ms in levels))
        return SpeakerAttribution(
            intervals=intervals,
            complete=complete,
            available=available,
            speaker_slots=ordered_slots,
            speakers=speakers,
            is_background=len(results) == len(self.parts) and bool(results) and all(r.is_background for r in results),
            loudness_db=loudness_db,
            filled=any(r.filled for r in results),
            audio_start_ms=start_ms,
            audio_end_ms=end_ms,
        )
