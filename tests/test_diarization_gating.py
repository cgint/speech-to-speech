from threading import Event

import numpy as np
import pytest

from speech_to_speech.diarization.gating import LevelGate, NeighbourAttributor, segment_db
from speech_to_speech.diarization.streaming import SpeakerSegment
from speech_to_speech.diarization.worker import DiarizationWorker
from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.VAD.vad_handler import VADHandler
from tests.test_diarization_worker import RecordingDiarizer, running, wait_result


def test_segment_db_uses_padded_slice_and_float64_rms():
    audio = np.arange(12, dtype=np.int16) * 300
    expected = 20 * np.log10(np.sqrt(np.mean(audio[:4].astype(np.float64) ** 2)) + 1e-9)
    assert segment_db(audio, 10, 0, 0.3) == pytest.approx(expected)
    assert segment_db(audio, 10, 0, 0, pad_s=0) == pytest.approx(-180)
    assert segment_db(audio, 10, 3, 4) == -120


def test_level_gate_cold_start_adaptation_and_clamping():
    gate = LevelGate()
    assert gate.threshold == -55
    assert gate.is_foreground(-55)
    assert not gate.is_foreground(-55.01)
    levels = [-20, -19, -18, -17, -16, -15, -14, -13]
    for db in levels[:-1]:
        gate.record_reference(db)
        assert gate.threshold == -55
    gate.record_reference(levels[-1])
    assert gate.threshold == pytest.approx(np.percentile(levels, 90) - 35)
    assert gate.set_gap_db(-1) == 0
    assert gate.set_gap_db(81) == 80
    assert gate.set_gap_db(25) == 25
    assert gate.threshold == pytest.approx(np.percentile(levels, 90) - 25)


def test_neighbour_uses_closest_eligible_gap_then_lower_slot():
    neighbour = NeighbourAttributor()
    previous = (0, 1.5, 3, True)
    following = (3.5, 4, 1, True)
    assert neighbour.resolve(2, 3, prev_seg=previous, next_seg=following) == 1
    assert neighbour.resolve(2, 3, prev_seg=previous, next_seg=(3.75, 4, 1, True)) == 3
    assert neighbour.resolve(2, 3, next_seg=(4, 5, 0, True)) == 0
    assert neighbour.resolve(2, 3, next_seg=(4.01, 5, 0, True)) is None
    neighbour.record(*previous)
    assert neighbour.resolve(2, 3) == 3
    assert neighbour.resolve(3, 4) is None
    assert neighbour.resolve(2, 3, prev_seg=(*previous[:3], False), next_seg=(*following[:3], False)) is None


def test_worker_resets_gate_defaults_before_next_session_starts():
    gate = LevelGate(gap_db=24, min_history=1)
    worker = DiarizationWorker(RecordingDiarizer(), Event(), level_gate=gate)
    gate.record_reference(-10)
    worker.set_gate_gap_db(70)

    worker.reset_session()

    assert gate.gap_db == 24
    assert gate.history == []
    # The new client can override the default before the model sees any audio.
    worker.set_gate_gap_db(40)
    audio = np.full(4, 0.01, dtype=np.float32)
    with running(worker):
        worker.append_audio(audio, 0)
        assert not wait_result(worker.finalize(0, 4, audio)).is_background
    assert gate.gap_db == 40


def test_stt_snapshot_gates_quiet_vad_audio_while_model_is_blocked():
    model = RecordingDiarizer()
    model.release.clear()
    worker = DiarizationWorker(model, Event(), level_gate=LevelGate())
    vad = object.__new__(VADHandler)
    vad.diarization_worker = worker
    vad.sample_rate = model.sample_rate
    vad._total_samples = 4
    vad._speculative_audio_prefix = None
    audio = np.full(4, 0.0001, dtype=np.float32)
    with running(worker):
        worker.append_audio(audio, 0)
        assert model.entered.wait(1)
        pending = vad._speaker_pending(len(audio), audio=audio)
        source = VADAudio(audio=audio, speaker_pending=pending)
        stt = object.__new__(BaseSTTHandler)
        result = stt.output_for_queue(Transcription(text="quiet"), source).speaker_attribution

        assert not result.complete and result.is_background
        assert result.loudness_db == pytest.approx(-80, abs=0.001)
        assert (result.audio_start_ms, result.audio_end_ms) == (0, 200)
        # An update while inference runs applies to later utterances.
        worker.set_gate_gap_db(80)
        model.release.set()
        assert wait_result(pending).is_background


class GateDiarizer:
    sample_rate = 16000

    def __init__(self):
        self.primed_speakers = {2: "Ada"}
        self.slot = None
        self.processed_seconds = 0
        self.release = Event()

    def reset(self):
        self.primed_speakers.clear()

    def speaker_name(self, slot):
        return self.primed_speakers.get(slot, f"speaker_{slot}")

    def push(self, audio, *, sample_rate):
        # Raw VAD loudness is independent of this synthetic model decision.
        self.slot = 2 if audio[0] > 0 else None
        self.processed_seconds += len(audio) / sample_rate
        return []

    @property
    def active_segments(self):
        return (SpeakerSegment(self.slot, 0, self.processed_seconds),) if self.slot is not None else ()

    def finish_utterance(self):
        result = list(self.active_segments)
        self.processed_seconds = 0
        return result


def test_worker_gates_fills_and_keeps_only_direct_loudness_references():
    gate = LevelGate(min_history=1)
    worker = DiarizationWorker(GateDiarizer(), Event(), level_gate=gate, neighbour_attributor=NeighbourAttributor())
    assert worker.primed_speakers == {2: "Ada"}
    assert worker.set_gate_gap_db(100) == 80
    assert worker.set_gate_gap_db(35) == 35

    def submit(ms, amplitude):
        start = ms * 16
        audio = np.full(1600, amplitude, dtype=np.float32)
        worker.append_audio(audio, start)
        return wait_result(worker.finalize(start, start + len(audio), audio=audio))

    with running(worker):
        direct = submit(1000, 0.1)
        assert direct.speaker_slots == (2,)
        assert direct.speakers == ("Ada",)
        assert direct.for_llm("hello") == "[Ada] hello"
        assert (direct.audio_start_ms, direct.audio_end_ms) == (1000, 1100)
        assert direct.loudness_db == pytest.approx(-20)
        assert direct.complete and not direct.is_background and not direct.filled

        quiet = submit(1200, 0.0001)
        assert quiet.is_background and quiet.loudness_db == pytest.approx(-80, abs=0.001)
        assert quiet.speakers == quiet.speaker_slots == ()
        assert quiet.intervals == []

        filled = submit(1600, -0.03)
        assert filled.filled and not filled.is_background
        assert filled.speakers == ("Ada",)
        assert filled.speaker_slots == (2,)
        assert [(i.speaker, i.start, i.end) for i in filled.intervals] == [(2, 0, pytest.approx(0.1))]

        orphan = submit(2200, -0.03)
        assert orphan.is_background and not orphan.filled
        assert orphan.speakers == ()
        assert gate.history == [pytest.approx(-20)]

        worker.reset_session()
        after_reset = submit(500, -0.03)
        assert after_reset.is_background
        assert not gate.history
        assert worker.primed_speakers == {}


def test_vad_passes_raw_utterance_audio_and_sample_bounds():
    worker = DiarizationWorker(GateDiarizer(), Event(), level_gate=LevelGate())
    vad = object.__new__(VADHandler)
    vad.diarization_worker = worker
    vad.sample_rate = 16000
    vad._total_samples = 4800
    vad._speculative_audio_prefix = None
    audio = np.full(1600, 0.05, dtype=np.float32)
    with running(worker):
        worker.append_audio(np.ones_like(audio), 3200)
        result = wait_result(vad._speaker_pending(len(audio), audio=audio))
        assert result.loudness_db == pytest.approx(20 * np.log10(0.05))
        assert (result.audio_start_ms, result.audio_end_ms) == (200, 300)


def test_reopened_utterance_preserves_gating_metadata():
    worker = DiarizationWorker(
        GateDiarizer(), Event(), level_gate=LevelGate(), neighbour_attributor=NeighbourAttributor()
    )
    first = np.full(1600, 0.1, dtype=np.float32)
    second = np.full(3200, -0.05, dtype=np.float32)
    with running(worker):
        worker.append_audio(first, 1600)
        prefix = worker.finalize(1600, 3200, first)
        worker.append_audio(second, 6400)
        pending = worker.finalize(6400, 9600, second).with_prefix(prefix, 0.1)
        result = wait_result(pending)
        assert result.speaker_slots == (2,)
        assert result.speakers == ("Ada",)
        assert result.filled and not result.is_background
        assert (result.audio_start_ms, result.audio_end_ms) == (100, 600)
        assert result.loudness_db == pytest.approx(10 * np.log10((0.1**2 + 2 * 0.05**2) / 3))
        assert [i.start for i in result.intervals] == [0, 0.1]


def test_disabled_gate_preserves_unlabelled_foreground_and_reports_sample_bounds():
    worker = DiarizationWorker(GateDiarizer(), Event())
    assert worker.set_gate_gap_db(30) is None
    audio = np.zeros(1600, dtype=np.float32)
    with running(worker):
        worker.append_audio(audio, 1600)
        result = wait_result(worker.finalize(1600, 3200, audio=audio))
        assert result.complete and not result.is_background and not result.filled
        assert result.loudness_db is None
        assert (result.audio_start_ms, result.audio_end_ms) == (100, 200)
