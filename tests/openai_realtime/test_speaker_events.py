from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speech_to_speech.pipeline.events import SpeechStartedEvent, SpeechStoppedEvent, TranscriptionCompletedEvent
from speech_to_speech.pipeline.messages import GenerateResponseRequest
from speech_to_speech.pipeline.speaker_metadata import SpeakerAttribution, SpeakerInterval
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker


def test_session_announces_primed_speakers(service, conn_id):
    assert [event.type for event in service.build_initial_events(conn_id)] == ["session.created"]
    service.diarization_worker = SimpleNamespace(diarizer=SimpleNamespace(primed_speakers={1: "Alice", 0: "Bob"}))
    created, primed = service.build_initial_events(conn_id)
    assert created.type == "session.created"
    assert primed.type == "speech_to_speech.diarization.primed"
    assert [speaker.model_dump() for speaker in primed.speakers] == [
        {"slot": 0, "name": "Bob", "primed": True},
        {"slot": 1, "name": "Alice", "primed": True},
    ]


@pytest.mark.parametrize("is_background, filled", [(False, False), (True, False), (False, True)])
def test_transcription_emits_speaker_event_and_gates_response(
    service, conn_id, runtime_config, text_prompt_queue, is_background, filled
):
    fields = {
        "speaker_id": None if is_background else "Alice",
        "speaker_slot": None if is_background else 0,
        "speakers": [] if is_background else ["Alice"],
        "is_background": is_background,
        "loudness_db": -42.0,
        "filled": filled,
        "audio_start_ms": 100,
        "audio_end_ms": 700,
    }
    attribution = SpeakerAttribution(
        intervals=[] if is_background else [SpeakerInterval(speaker=0, start=0, end=0.6)],
        speaker_slots=() if is_background else (0,),
        speakers=tuple(fields["speakers"]),
        is_background=is_background,
        filled=filled,
        loudness_db=-42.0,
        audio_start_ms=100,
        audio_end_ms=700,
    )
    event = TranscriptionCompletedEvent(transcript="Hello", speaker_attribution=attribution)

    completed, speaker = service.dispatch_pipeline_event(conn_id, event)

    assert completed.type == "conversation.item.input_audio_transcription.completed"
    assert completed.transcript == "Hello"
    assert "speaker_event" not in completed.model_dump()
    assert speaker.type == "speech_to_speech.speaker.attributed"
    assert speaker.item_id == completed.item_id
    assert speaker.transcript == "Hello"
    assert speaker.model_dump(include=set(fields)) == fields

    messages = [entry for entry in runtime_config.chat.to_transformers_chat() if entry["role"] == "user"]
    if is_background:
        assert messages == []
        assert text_prompt_queue.empty()
        assert not service._state(conn_id).response_pending
        retrieve = service.parse_client_event({"type": "conversation.item.retrieve", "item_id": completed.item_id})
        (retrieved,) = service.handle_conversation_item_retrieve(conn_id, retrieve)
        assert retrieved.type == "conversation.item.retrieved"
        assert retrieved.item.content[0].type == "input_audio"
        assert retrieved.item.content[0].transcript == "Hello"

        delete = service.parse_client_event({"type": "conversation.item.delete", "item_id": completed.item_id})
        (deleted,) = service.handle_conversation_item_delete(conn_id, delete)
        assert deleted.type == "conversation.item.deleted"
        (missing,) = service.handle_conversation_item_retrieve(conn_id, retrieve)
        assert missing.error.type == "conversation_item_not_found"
    else:
        assert [message["content"] for message in messages] == ["[Alice] Hello"]
        assert isinstance(text_prompt_queue.get_nowait(), GenerateResponseRequest)


def test_background_speaker_event_waits_for_the_final_transcript(service, conn_id, text_prompt_queue, monkeypatch):
    now = 100.0
    monkeypatch.setattr("speech_to_speech.pipeline.speculative_turns.time", SimpleNamespace(monotonic=lambda: now))
    tracker = service.speculative_turns = SpeculativeTurnTracker()
    turn_id, revision = tracker.start_turn()
    turn = {"turn_id": turn_id, "turn_revision": revision}
    service.dispatch_pipeline_event(conn_id, SpeechStartedEvent(**turn))
    service.dispatch_pipeline_event(conn_id, SpeechStoppedEvent(**turn))
    tracker.start_reopen_grace(turn_id, revision, grace_s=0.8)

    assert (
        service.dispatch_pipeline_event(
            conn_id,
            TranscriptionCompletedEvent(
                transcript="Background", speaker_attribution=SpeakerAttribution(is_background=True), **turn
            ),
        )
        == []
    )
    assert text_prompt_queue.empty()

    now += 1.0
    *_, completed, speaker = service.audio.resolve_input_terminals(conn_id)
    assert completed.type == "conversation.item.input_audio_transcription.completed"
    assert speaker.type == "speech_to_speech.speaker.attributed"
    assert speaker.item_id == completed.item_id
    assert service.audio.resolve_input_terminals(conn_id) == []

    turn_id, revision = tracker.start_turn()
    next_turn = {"turn_id": turn_id, "turn_revision": revision}
    service.dispatch_pipeline_event(conn_id, SpeechStartedEvent(**next_turn))
    service.dispatch_pipeline_event(conn_id, SpeechStoppedEvent(**next_turn))
    *_, empty = service.dispatch_pipeline_event(conn_id, TranscriptionCompletedEvent(transcript="", **next_turn))
    assert empty.item_id != completed.item_id
    retrieve = service.parse_client_event({"type": "conversation.item.retrieve", "item_id": completed.item_id})
    (retrieved,) = service.handle_conversation_item_retrieve(conn_id, retrieve)
    assert retrieved.type == "conversation.item.retrieved"
    assert retrieved.item.content[0].transcript == "Background"


def test_gate_update_event_changes_the_attached_worker(service):
    service.diarization_worker = Mock(**{"set_gate_gap_db.return_value": 80.0})
    event = service.parse_client_event({"type": "speech_to_speech.diarization.gate_update", "gap_db": 100})

    result = service.handle_diarization_gate_update(event)

    service.diarization_worker.set_gate_gap_db.assert_called_once_with(100.0)
    assert result.type == "speech_to_speech.diarization.gate_updated"
    assert result.gap_db == 80


@pytest.mark.parametrize("worker", [None, Mock(**{"set_gate_gap_db.return_value": None})])
def test_gate_update_errors_when_gate_is_disabled(service, worker):
    service.diarization_worker = worker
    event = service.parse_client_event(
        {"type": "speech_to_speech.diarization.gate_update", "event_id": "gate_request", "gap_db": 24}
    )

    result = service.handle_diarization_gate_update(event)

    assert result.type == "error"
    assert result.error.type == "invalid_request_error"
    assert result.error.code == "diarization_gate_disabled"
    assert result.error.event_id == "gate_request"
