import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from speech_to_speech.diarization.priming import (
    PrimeClip,
    PrimeError,
    assess_prime_clip,
    load_prime_clips,
    prime_diarizer,
    read_prime_wav,
)
from speech_to_speech.diarization.streaming import SpeakerSegment, StreamingDiarizer

SR = 16000


def write_wav(path, *, rate=SR, channels=1, width=2):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.array([-32768, 0, 16384, 32767], dtype="<i2").tobytes())
    return path


def test_pcm_normalization(tmp_path):
    samples = read_prime_wav(write_wav(tmp_path / "voice.wav"))
    assert samples.dtype == np.float32
    np.testing.assert_array_equal(samples, [-1, 0, 0.5, 32767 / 32768])


@pytest.mark.parametrize("format_args", [{"rate": 8000}, {"channels": 2}, {"width": 1}])
def test_rejects_wrong_wav_format(tmp_path, format_args):
    with pytest.raises(PrimeError):
        read_prime_wav(write_wav(tmp_path / "voice.wav", **format_args))


def test_rejects_missing_corrupt_and_truncated_wav(tmp_path):
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a WAV")
    truncated = write_wav(tmp_path / "short.wav")
    truncated.write_bytes(truncated.read_bytes()[:-1])
    for path in (corrupt, truncated, tmp_path / "missing.wav"):
        with pytest.raises(PrimeError):
            read_prime_wav(path)


def test_loads_explicit_then_sorted_directory_clips(tmp_path):
    explicit = write_wav(tmp_path / "has=equals.wav")
    directory = tmp_path / "voices"
    directory.mkdir()
    write_wav(directory / "z.wav")
    write_wav(directory / "a.wav")
    (directory / "a.json").write_text(json.dumps({"name": "Ada"}))
    clips = load_prime_clips([f"First={explicit}", f"Second={explicit}"], directory)
    assert [(c.name, c.path.name, c.sample_rate) for c in clips] == [
        ("First", "has=equals.wav", SR),
        ("Second", "has=equals.wav", SR),
        ("Ada", "a.wav", SR),
        ("z", "z.wav", SR),
    ]
    (directory / "z.json").write_text(json.dumps({"name": "First"}))
    with pytest.raises(PrimeError, match="duplicate"):
        load_prime_clips([f"First={explicit}"], directory)


@pytest.mark.parametrize("spec", ["voice.wav", "=voice.wav", "Name=", "  =voice.wav"])
def test_rejects_invalid_clip_specs(spec):
    with pytest.raises(PrimeError):
        load_prime_clips([spec])


@pytest.mark.parametrize(
    ("seconds", "amplitude", "error"), [(4, 0.1, "speech"), (10, 0.005, "dBFS"), (10, 0.4, "dBFS")]
)
def test_rejects_invalid_clip_levels(seconds, amplitude, error):
    with pytest.raises(PrimeError, match=error):
        assess_prime_clip(np.full(seconds * SR, amplitude))


def test_rejects_clipping_independently_of_rms():
    samples = np.full(10 * SR, 0.1)
    samples[::100] = -1
    with pytest.raises(PrimeError, match="clipping"):
        assess_prime_clip(samples)


@pytest.mark.parametrize(("seconds", "marginal"), [(5, True), (8, True), (10, False)])
def test_assessment_uses_active_frames(seconds, marginal):
    samples = np.concatenate((np.zeros(SR), np.full(seconds * SR, 0.1), np.full(SR, 0.001)))
    result = assess_prime_clip(samples)
    assert result.active_s == seconds
    assert result.active_rms_db == pytest.approx(-20)
    assert result.clip_pct == 0
    assert result.marginal is marginal
    assert bool(result.warnings) is marginal


class Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class Processor:
    feature_extractor = SimpleNamespace(sampling_rate=SR, hop_length=1600, n_fft=2)
    num_samples_first_audio_chunk = num_samples_per_audio_chunk = 1600
    num_mel_frames_per_step = 1

    def set_streaming_mode(self, mode):
        pass

    def audio_chunk_start(self, frame):
        return frame * 1600

    def __call__(self, audio, **kwargs):
        return Inputs(frames=len(audio) // 1600 or 1)


class Model:
    device = "cpu"
    dtype = torch.float32

    def __init__(self, logits):
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.caches = []

    def eval(self):
        return self

    def __call__(self, *, frames, speaker_cache, **kwargs):
        self.caches.append(speaker_cache)
        start = speaker_cache or 0
        return SimpleNamespace(logits=self.logits[None, start : start + frames], speaker_cache=start + frames)


class RecordingDiarizer(StreamingDiarizer):
    def __init__(self, logits):
        super().__init__(Processor(), Model(logits), threshold=0.8)
        self.chunks = []

    def push(self, audio, *, sample_rate):
        self.chunks.append(audio.copy())
        return super().push(audio, sample_rate=sample_rate)


def clip(name, n=5 * SR):
    return PrimeClip(name, Path(f"{name}.wav"), np.full(n, 0.1, dtype=np.float32))


def test_prefix_alignment_voting_and_live_timeline():
    diarizer = RecordingDiarizer(
        [[-3, 1]] * 45 + [[3, 1]] * 5 + [[0, 0]] * 10 + [[3, -3]] * 51 + [[0, 0]] * 20 + [[-3, 3]] * 2
    )
    ada, bob = clip("Ada"), clip("Bob", 5 * SR + 10)
    result = prime_diarizer(diarizer, [ada, bob])
    assert result.slot_to_name == {1: "Ada", 0: "Bob"}
    assert result.skip_frames == 131
    assert result.prefix_samples == 131 * 1600
    assert result.assessments["Ada"].marginal
    assert all(len(chunk) == 1600 for chunk in diarizer.chunks)
    np.testing.assert_array_equal(
        np.concatenate(diarizer.chunks),
        np.concatenate((ada.samples, np.zeros(SR), bob.samples, np.zeros(2 * SR + 1590))),
    )
    assert diarizer.processed_seconds == 0
    assert diarizer.attribute(0, 1600) == ()
    assert diarizer.speaker_name(1) == "Ada"
    assert diarizer.speaker_name(3) == "speaker_3"
    assert not diarizer.push(np.ones(1600), sample_rate=SR)
    assert diarizer.model.caches[-1] == 131
    assert diarizer.attribute(0, 1600) == (1,)
    assert diarizer.finish_utterance() == [SpeakerSegment(1, 0, 0.1)]
    assert diarizer.processed_seconds == 0
    assert diarizer.speaker_name(1) == "Ada"
    diarizer.reset_session()
    assert diarizer.processed_seconds == 0
    assert diarizer.attribute(0, 1600) == ()
    diarizer.push(np.ones(1600), sample_rate=SR)
    assert diarizer.model.caches[-1] == 131
    assert diarizer.attribute(0, 1600) == (1,)
    diarizer.reset()
    assert diarizer.primed_speakers == {}


@pytest.mark.parametrize(
    ("logits", "clips", "error"),
    [
        ([[3, -3]] * 130, [clip("Ada"), clip("Bob")], "collision"),
        ([[0, 0]] * 70, [clip("Ada")], "no.*slot"),
        ([[3, -3]] * 29 + [[0, 0]] * 41, [clip("Ada")], "no.*slot"),
        ([[3, -3]] * 44 + [[-3, 3]] * 6 + [[0, 0]] * 20, [clip("Ada")], "no.*slot"),
    ],
)
def test_failed_voting_leaves_no_primed_state(logits, clips, error):
    diarizer = RecordingDiarizer(logits)
    with pytest.raises(PrimeError, match=error):
        prime_diarizer(diarizer, clips)
    assert diarizer.primed_speakers == {}
    assert diarizer.processed_seconds == 0


def test_validation_can_be_disabled_and_alignment_is_optional():
    diarizer = RecordingDiarizer([[3, -3]] * 32)
    tiny = clip("Ada", 3 * SR + 760)
    result = prime_diarizer(diarizer, [tiny], trail_s=0, align_frames=False, validate=False)
    assert result.prefix_samples == len(tiny.samples)
    assert result.skip_frames == 30
    assert result.assessments == {}
    assert len(diarizer.chunks[-1]) == 760
    diarizer.push(np.ones(1600 - 760), sample_rate=SR)
    assert diarizer.finish() == [SpeakerSegment(0, 0, (1600 - 760) / SR)]
