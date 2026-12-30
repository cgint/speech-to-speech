"""Typed Realtime extensions for speaker attribution and diarization settings."""

from typing import Literal

from pydantic import BaseModel, FiniteFloat


class PrimedSpeakerInfo(BaseModel):
    slot: int
    name: str
    primed: bool = True


class DiarizationPrimedEvent(BaseModel):
    type: Literal["speech_to_speech.diarization.primed"] = "speech_to_speech.diarization.primed"
    event_id: str
    speakers: list[PrimedSpeakerInfo]


class SpeakerAttributedEvent(BaseModel):
    type: Literal["speech_to_speech.speaker.attributed"] = "speech_to_speech.speaker.attributed"
    event_id: str
    item_id: str
    transcript: str
    speaker_id: str | None = None
    speaker_slot: int | None = None
    speakers: list[str]
    is_background: bool = False
    loudness_db: float | None = None
    filled: bool = False
    audio_start_ms: int | None = None
    audio_end_ms: int | None = None


class DiarizationGateUpdatedEvent(BaseModel):
    type: Literal["speech_to_speech.diarization.gate_updated"] = "speech_to_speech.diarization.gate_updated"
    event_id: str
    gap_db: float


class DiarizationGateUpdateEvent(BaseModel):
    type: Literal["speech_to_speech.diarization.gate_update"] = "speech_to_speech.diarization.gate_update"
    event_id: str | None = None
    gap_db: FiniteFloat
