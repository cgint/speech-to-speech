import sys
import wave
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from speech_to_speech.STT import parakeet_tdt_handler
from speech_to_speech.STT.parakeet_tdt_handler import ParakeetTDTSTTHandler

ULTRA_MODEL = "selcukkubur/parakeet-ultra-mlx"
V3_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"


@pytest.mark.parametrize("alias, expected", [("ultra", ULTRA_MODEL), ("v3", V3_MODEL)])
def test_mlx_model_aliases(monkeypatch, alias, expected):
    model = Mock()
    generate = ModuleType("mlx_audio.stt.generate")
    generate.load_model = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, generate.__name__, generate)
    monkeypatch.setattr(parakeet_tdt_handler, "warm_language_detector", Mock())
    monkeypatch.setattr(ParakeetTDTSTTHandler, "warmup", Mock())

    handler = object.__new__(ParakeetTDTSTTHandler)
    handler.setup(model_name=alias, device="mps", enable_live_transcription=True)

    generate.load_model.assert_called_once_with(expected)
    assert handler.backend == "mlx"
    assert handler.model_name == expected
    assert handler.streaming_handler.model is model


@pytest.mark.parametrize("model_name", [None, V3_MODEL])
def test_cli_selects_parakeet_ultra(model_name):
    from speech_to_speech.s2s_pipeline import parse_arguments

    flags = ["--parakeet_tdt_model_name", model_name] if model_name else []
    args = parse_arguments(["--stt", "parakeet-ultra", *flags])
    assert args.module_kwargs.stt == "parakeet-ultra"
    assert args.stt_backend.name == "parakeet-ultra"
    assert args.stt_backend.config["model_name"] == (model_name or ULTRA_MODEL)
    assert args.stt_backend.spec.create_handler is parse_arguments([]).stt_backend.spec.create_handler


def test_cli_accepts_repeated_and_comma_separated_priming_clips():
    from speech_to_speech.s2s_pipeline import parse_arguments

    options = parse_arguments(
        [
            "--diarization",
            "--diarization_prime",
            "Alice=a.wav,Bob=b.wav",
            "--diarization-prime=Carol=c.wav",
            "--diarization_prime_dir",
            "clips",
            "--diarization_loudness_gate",
            "--diarization_gate_gap_db",
            "24",
            "--diarization_neighbour_max_gap_s",
            "0.75",
        ]
    ).module_kwargs
    assert options.diarization_prime == "Alice=a.wav,Bob=b.wav,Carol=c.wav"
    assert options.diarization_prime_dir == "clips"
    assert options.diarization_loudness_gate
    assert options.diarization_gate_gap_db == 24
    assert options.diarization_neighbour_max_gap_s == 0.75


def test_cached_ultra_checkpoint_loads_and_decodes(monkeypatch):
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(ULTRA_MODEL, "config.json")
    if not isinstance(config, str):
        pytest.skip("Ultra checkpoint is unavailable in the local Hugging Face cache")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    mx = pytest.importorskip("mlx.core")
    load_model = pytest.importorskip("mlx_audio.stt.generate").load_model

    model = load_model(ULTRA_MODEL, local_files_only=True)
    result = model.decode_chunk(mx.array(np.zeros(16000, dtype=np.float32)), verbose=False)
    assert isinstance(result.text, str)
    assert isinstance(result.sentences, list)


@pytest.mark.parametrize("as_sequence", [False, True])
def test_configured_ultra_pipeline_primes_and_enables_gate(tmp_path, monkeypatch, as_sequence):
    from speech_to_speech import s2s_pipeline
    from speech_to_speech.config import load_config, resolve_config
    from speech_to_speech.configured_runtime import _adapt
    from speech_to_speech.diarization import StreamingDiarizer, priming

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    alice_wav = tmp_path / "a.wav"
    bob_wav = clips_dir / "Bob.wav"
    carol_wav = tmp_path / "c.wav"
    for clip_path in (alice_wav, bob_wav, carol_wav):
        with wave.open(str(clip_path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(np.full(160, 4096, dtype="<i2").tobytes())
    specs = ["Alice=a.wav", f"Carol={carol_wav}"]
    prime_option = repr(specs) if as_sequence else repr(",".join(specs))
    path = tmp_path / "config.yaml"
    path.write_text(
        f"""schema_version: 1
blocks:
  vad: {{kind: vad, backend: silero}}
  stt: {{kind: stt, backend: parakeet-ultra}}
  llm: {{kind: llm, backend: chat-completions}}
  tts: {{kind: tts, backend: pocket}}
pipelines:
  meeting:
    stages: {{vad: vad, stt: stt, llm: llm, tts: tts}}
    options:
      diarization: true
      diarization_prime: {prime_option}
      diarization_prime_dir: clips
      diarization_loudness_gate: true
      diarization_gate_gap_db: 24
      diarization_neighbour_max_gap_s: 0.75
"""
    )
    config = resolve_config(load_config(path), environ={})
    assert config.pipelines["meeting"].stages["stt"].selection.config["model_name"] == ULTRA_MODEL
    args = _adapt(config)["meeting"]

    diarizer = SimpleNamespace(sample_rate=16000, warmup=Mock(), primed_speakers={0: "Alice"})
    monkeypatch.setattr(StreamingDiarizer, "from_pretrained", Mock(return_value=diarizer))
    monkeypatch.setattr(priming, "prime_diarizer", Mock())
    monkeypatch.setattr(s2s_pipeline, "VADHandler", Mock(return_value=SimpleNamespace()))
    monkeypatch.setattr(s2s_pipeline, "create_backend_handler", lambda *args: SimpleNamespace())

    unit = s2s_pipeline._build_pipeline_unit(
        index=0,
        stop_event=Event(),
        module_kwargs=args.module_kwargs,
        vad_handler_kwargs=args.vad_handler_kwargs,
        stt_backend=args.stt_backend,
        llm_backend=args.llm_backend,
        tts_backend=args.tts_backend,
    )

    priming.prime_diarizer.assert_called_once()
    actual_diarizer, clips = priming.prime_diarizer.call_args.args
    assert actual_diarizer is diarizer
    assert [(clip.name, clip.path) for clip in clips] == [("Alice", alice_wav), ("Carol", carol_wav), ("Bob", bob_wav)]
    for clip in clips:
        np.testing.assert_array_equal(clip.samples, np.full(160, 0.125))
    worker = unit.service.diarization_worker
    assert worker is unit.handlers[0].diarization_worker
    assert worker.level_gate.gap_db == 24
    assert worker.neighbour_attributor.max_gap_s == 0.75
