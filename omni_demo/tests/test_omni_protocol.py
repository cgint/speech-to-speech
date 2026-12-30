import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from omni import protocol
from omni.media import AudioBuffer, VideoBuffer, pcm16
from omni.tools import ToolLedger, native_tools


def jpeg(color="red"):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, "JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("mode", ["audio", "omni"])
def test_native_envelopes(mode):
    names = ["canvas_add_card", "canvas_update_card", "canvas_remove_card", "web_search", "custom", "camera_snapshot"]
    tools = [dict(type="function", name=n, description=n, parameters={"type": "object"}) for n in names]
    native = native_tools(tools, mode)
    expected = [
        {"type": "function", "function": dict(name=n, description=n, parameters={"type": "object"})}
        for n in (names if mode == "audio" else names[:-1])
    ]
    assert protocol.session_init(mode, "help", native) == {
        "type": "session.init",
        "payload": dict(
            mode="full_duplex",
            fc_duplex=True,
            input_mode=mode,
            use_tts=True,
            generate_audio=True,
            system=dict(segments=[dict(kind="text", text="help")], tools=expected),
        ),
    }
    frames = [] if mode == "audio" else [jpeg()]
    assert protocol.input_append(3, bytes(64000), frames) == {
        "type": "input.append",
        "input": dict(
            input_id="3", sample_rate=16000, audio=base64.b64encode(bytes(64000)).decode(), video_frames=frames
        ),
    }
    with pytest.raises(ValueError):
        protocol.input_append(1, bytes(63996), frames)
    assert protocol.session_close() == {"type": "session.close"}


def test_invalid_mode_and_sample_rate():
    with pytest.raises(ValueError):
        protocol.session_init("camera", "help", [])
    with pytest.raises(ValueError):
        protocol.spoken_delta({"audio": base64.b64encode(b"\x00\x00").decode(), "sample_rate": 16000})


@pytest.mark.parametrize("rate", [24000, 48000])
def test_one_second_accumulation_and_remainder(rate):
    audio = AudioBuffer(rate)
    for chunk in np.array_split(np.full(rate + rate // 2, 16384, dtype="<i2"), 37):
        audio.append(chunk.tobytes())
    unit = np.frombuffer(audio.take(), dtype="<f4")
    assert len(unit) == 16000
    np.testing.assert_allclose(unit[100:-100], 0.5, atol=1e-4)
    partial = np.frombuffer(audio.take(), dtype="<f4")
    np.testing.assert_allclose(partial[100:7900], 0.5, atol=1e-4)
    assert not partial[8100:].any()
    assert audio.take() == bytes(64000)
    with pytest.raises(ValueError):
        audio.append(b"\x00")


def test_outbound_audio_clips_without_wrapping():
    assert (
        pcm16(np.array([-2, -1, 0, 0.5, 1, 2], dtype="<f4").tobytes())
        == np.array([-32768, -32768, 0, 16384, 32767, 32767], dtype="<i2").tobytes()
    )


def test_video_requires_consent_and_real_jpeg():
    buffer = VideoBuffer()
    assert buffer.frames("audio") == []
    with pytest.raises(ValueError):
        buffer.frames("omni")
    with pytest.raises(ValueError):
        buffer.update("YWJj")
    buffer.update(jpeg())
    buffer.update(jpeg("blue"))
    assert buffer.frames("omni") == [jpeg("blue")]
    assert buffer.frames("audio") == []


@pytest.mark.parametrize(
    "kind",
    [
        "session.created",
        "session.closed",
        "response.unit.started",
        "response.unit.committed",
        "response.unit.metrics",
        "response.non_spoken.end",
        "response.tool_call.begin",
        "response.tool_call.delta",
        "response.tool_call.done",
    ],
)
def test_parse_control_events(kind):
    data = {
        "type": kind,
        "session_id": "s",
        "unit_index": 1,
        "reason": "no_action",
        "tool_call_id": "tc",
        "steps": [{"kind": "text", "text": "<"}],
        "call": {"name": "custom", "arguments": {}},
    }
    assert protocol.parse(json.dumps(data)) == data


@pytest.mark.parametrize("reason", ["listen", "turn_eos", "slot_eos", "tts_pad"])
def test_parse_end(reason):
    data = {"type": "response.spoken.end", "unit_index": 1, "reason": reason}
    assert protocol.parse(json.dumps(data))["reason"] == reason


def test_replayed_done_does_not_authorize_another_result():
    ledger = ToolLedger()
    event = {"tool_call_id": "tc", "call": {"name": "web_search", "arguments": {"query": "abc"}}}
    assert ledger.register(event)["name"] == "web_search"
    assert ledger.result("tc", "ok") == {"type": "tool_result", "tool_call_id": "tc", "content": "ok"}
    assert ledger.register(event) is None
    with pytest.raises(ValueError):
        ledger.result("tc", "again")
