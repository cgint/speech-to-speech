"""Wire format of llama-omni-server's full-duplex FC WebSocket."""

import base64
import json
from typing import Any

Event = dict[str, Any]


def session_init(mode: str, instructions: str, tools: list[Event]) -> Event:
    if mode not in ("audio", "omni"):
        raise ValueError("omni_input_mode must be audio or omni")
    return {
        "type": "session.init",
        "payload": {
            "mode": "full_duplex",
            "fc_duplex": True,
            "input_mode": mode,
            "use_tts": True,
            "generate_audio": True,
            "system": {"segments": [{"kind": "text", "text": instructions}], "tools": tools},
        },
    }


def input_append(index: int, audio: bytes, frames: list[str]) -> Event:
    if len(audio) != 16000 * 4 or len(frames) > 1:
        raise ValueError("Expected one second of float32 audio and at most one JPEG")
    return {
        "type": "input.append",
        "input": {
            "input_id": str(index),
            "sample_rate": 16000,
            "audio": base64.b64encode(audio).decode("ascii"),
            "video_frames": frames,
        },
    }


def tool_result(call_id: str, content: str) -> Event:
    return {"type": "tool_result", "tool_call_id": call_id, "content": content}


def session_close() -> Event:
    return {"type": "session.close"}


def parse(message: str | bytes) -> Event:
    """Preserve native metrics and optional fields, including across schema revisions."""
    event = json.loads(message)
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise ValueError("Invalid Omni event")
    kind = event["type"]
    if kind == "session.created":
        if not event.get("session_id"):
            raise ValueError("Missing Omni session id")
    elif kind.startswith(("response.unit.", "response.spoken.", "response.non_spoken.")):
        if not isinstance(event.get("unit_index"), int):
            raise ValueError("Missing Omni unit index")
        if kind == "response.spoken.end" and event.get("reason") not in ("listen", "turn_eos", "tts_pad", "slot_eos"):
            raise ValueError("Unknown spoken end reason")
    elif kind.startswith("response.tool_call.") and not isinstance(event.get("tool_call_id"), str):
        raise ValueError("Missing Omni tool call id")
    return event


def spoken_delta(event: Event) -> tuple[str, bytes]:
    text = "".join(step["text"] for step in event.get("steps", []) if step.get("kind") == "text")
    if event.get("audio") and event.get("sample_rate") != 24000:
        raise ValueError("Expected 24 kHz Omni output")
    return text, base64.b64decode(event.get("audio") or "", validate=True)
