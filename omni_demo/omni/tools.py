"""Bridge client-executed realtime functions to native duplex function calls."""

import json
from uuid import uuid4

from .protocol import Event, tool_result


def native_tools(tools: list[Event], mode: str) -> list[Event]:
    if not isinstance(tools, list):
        raise ValueError("Expected a list of tools")
    result = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Omni supports client function tools only")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Missing function name")
        if name == "camera_snapshot" and mode == "omni":
            continue
        function = {
            "name": name,
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
        }
        result.append({"type": "function", "function": function})
    return result


class ToolLedger:
    def __init__(self):
        self._pending: set[str] = set()
        self._completed: set[str] = set()

    def register(self, event: Event) -> Event | None:
        # Only done.call contains the structured arguments. Delta steps are XML.
        call_id = event["tool_call_id"]
        call = event.get("call")
        if not call or call_id in self._pending or call_id in self._completed:
            return None
        self._pending.add(call_id)
        return {
            "type": "function_call",
            "object": "realtime.item",
            "id": f"item_{uuid4().hex}",
            "status": "completed",
            "call_id": call_id,
            "name": call["name"],
            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
        }

    def result(self, call_id: str, output: str) -> Event:
        if not isinstance(call_id, str) or call_id not in self._pending:
            raise ValueError("Unknown or already answered tool call")
        if not isinstance(output, str):
            raise ValueError("Function output must be a string")
        self._pending.remove(call_id)
        self._completed.add(call_id)
        return tool_result(call_id, output)
