"""One native duplex conversation with a FastAPI WebSocket adapter."""

import asyncio
import base64
import logging
from typing import Any, Protocol
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from . import protocol
from .client import OmniClient, OmniSessionClosedError
from .media import AudioBuffer, VideoBuffer, pcm16
from .protocol import Event
from .tools import ToolLedger, native_tools

logger = logging.getLogger(__name__)

# The FC server drops is_final. Allow more than a full unit of TTS inactivity
# after turn_eos, restarting the grace period on every trailing audio chunk.
DRAIN_SECONDS = 1.25


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _extract_closed_reason(exc: BaseException) -> str | None:
    if isinstance(exc, OmniSessionClosedError):
        return exc.reason
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            reason = _extract_closed_reason(sub)
            if reason is not None:
                return reason
    return None


def _session_error_payload(exc: BaseException) -> tuple[dict[str, Any], str]:
    reason = _extract_closed_reason(exc)
    if reason and reason != "client_closed":
        message = (
            "Session context window full — click Start Call to begin a fresh session."
            if reason == "context_full"
            else f"Omni session closed by backend ({reason})"
        )
        close_reason = message.encode("utf-8")[:120].decode("utf-8", "ignore")
        return dict(type="server_error", code=reason, message=message), close_reason
    message = "Omni backend disconnected or unavailable"
    return dict(type="server_error", message=message), message


class RealtimeOutput(Protocol):
    """Deliver wire events and mono 24 kHz PCM16 over a transport."""

    kind: str

    async def send_event(self, event: dict[str, Any]) -> None: ...

    async def send_pcm24(self, pcm: bytes, context: dict[str, Any]) -> None: ...

    def discard_pending_audio(self) -> float: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


class WebSocketTransport:
    """FastAPI WebSocket adapter for OmniSession send and receive."""

    kind = "websocket"

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self._send_lock = asyncio.Lock()

    async def receive_event(self) -> dict[str, Any]:
        event = await self.websocket.receive_json()
        if not isinstance(event, dict):
            raise ValueError("Expected a JSON object")
        return event

    async def send_event(self, event: dict[str, Any]) -> None:
        async with self._send_lock:
            if self.websocket.application_state != WebSocketState.CONNECTED:
                return
            try:
                await self.websocket.send_json(event)
            except WebSocketDisconnect:
                logger.debug("Skipped event: websocket disconnected mid-send")
            except RuntimeError as exc:
                msg = str(exc)
                if "websocket.close" in msg or "websocket.disconnect" in msg or "response already completed" in msg:
                    logger.debug("Skipped event: websocket already closed (%s)", msg)
                else:
                    raise

    async def send_pcm24(self, pcm: bytes, context: dict[str, Any]) -> None:
        await self.send_event(
            {**context, "type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode("ascii")}
        )

    def discard_pending_audio(self) -> float:
        return 0.0

    async def close(self, code: int = 1000, reason: str = "") -> None:
        async with self._send_lock:
            if self.websocket.application_state != WebSocketState.CONNECTED:
                return
            try:
                await self.websocket.close(code=code, reason=reason)
            except Exception:
                pass


class OmniSession:
    def __init__(self, url: str, transport: RealtimeOutput, *, video_frame_ttl: float | None = None):
        self.id = _id("sess")
        self.transport = transport
        self.client = OmniClient(url)
        self.audio = AudioBuffer(48000 if transport.kind == "webrtc" else 24000)
        self.video: VideoBuffer | None = None
        self._video_frame_ttl = video_frame_ttl
        self.tools = ToolLedger()
        self.config: Event = {
            "type": "realtime",
            "id": self.id,
            "omni_input_mode": "audio",
            "tools": [],
            "instructions": "",
            "output_modalities": ["audio"],
            "audio": {side: {"format": {"type": "audio/pcm", "rate": 24000}} for side in ("input", "output")},
        }
        self._configured = asyncio.Event()
        self._ready = asyncio.Event()
        self._runner: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._response: Event | None = None
        self._message: Event | None = None
        self._transcript = ""
        self._last_unit = -1
        self._ended_unit = -1
        self._closed_unit = -1
        self._playback_id: str | None = None
        self._suppress = False
        self._closing_unit: int | None = None
        self._drain_until = 0.0

    async def emit(self, kind: str, **fields) -> None:
        await self.transport.send_event({"type": kind, "event_id": _id("event"), **fields})

    async def open(self) -> None:
        if self._runner is not None:
            return
        await self.emit("session.created", session=self.config)
        self._runner = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._runner:
            self._runner.cancel()
            await asyncio.gather(self._runner, return_exceptions=True)

    def _init(self, config: Event) -> Event:
        mode = config["omni_input_mode"]
        if not isinstance(config["instructions"], str):
            raise ValueError("Expected text instructions")
        return protocol.session_init(mode, config["instructions"], native_tools(config["tools"], mode))

    async def _run(self) -> None:
        try:
            # Let the client respond to session.created before selecting defaults.
            try:
                await asyncio.wait_for(self._configured.wait(), 1)
            except TimeoutError:
                self._configured.set()
            async with asyncio.TaskGroup() as group:
                group.create_task(self.client.run(self._init(self.config), self._upstream))
                group.create_task(self._cadence())
        except Exception as exc:
            logger.warning("Omni session %s ended: %s", self.id, exc)
            error_payload, close_reason = _session_error_payload(exc)
            try:
                await self.emit("error", error=error_payload)
            finally:
                await self.transport.close(code=1011, reason=close_reason)

    async def _cadence(self) -> None:
        await self._ready.wait()
        mode = self.config["omni_input_mode"]
        clock = asyncio.get_running_loop().time
        tick = clock() + 1
        index = 0
        missing_frames = 0
        stale_emitted = False
        while True:
            # The input clock stays independent of model output and playback.
            await asyncio.sleep(max(0, min(tick, self._drain_until or tick) - clock()))
            if self._drain_until and clock() >= self._drain_until:
                async with self._lock:
                    if self._drain_until and clock() >= self._drain_until:
                        await self._finish()
            if clock() >= tick:
                tick = max(tick + 1, clock())
                # The native video protocol forbids audio-only units. During
                # revocation or stale video, discard capture rather than
                # retaining private media or repeating expired frames.
                if mode == "omni":
                    if self.video is None:
                        self.audio.clear()
                        stale_emitted = False
                        continue
                    try:
                        frames = self.video.frames(mode)
                    except ValueError:
                        self.audio.clear()
                        if self.video.stale:
                            missing_frames = 0
                            if not stale_emitted:
                                stale_emitted = True
                                await self.emit(
                                    "error",
                                    error=dict(
                                        type="invalid_request_error",
                                        code="video_frame_stale",
                                        message="Video frame stale; pausing video transmission until fresh frames arrive",
                                    ),
                                )
                        else:
                            stale_emitted = False
                            missing_frames += 1
                            if missing_frames == 5:
                                await self.emit(
                                    "error",
                                    error=dict(type="invalid_request_error", message="Omni requires a JPEG frame"),
                                )
                        continue
                    stale_emitted = False
                else:
                    frames = self.video.frames(mode) if self.video else []
                missing_frames = 0
                index += 1
                self.client.send(protocol.input_append(index, self.audio.take(), frames))

    async def handle(self, event: Event) -> None:
        async with self._lock:
            try:
                await self._dispatch(event)
            except ValueError as exc:
                await self.emit(
                    "error", error=dict(type="invalid_request_error", message=str(exc), event_id=event.get("event_id"))
                )

    async def _dispatch(self, event: Event) -> None:
        kind = event.get("type")
        if kind == "session.update":
            update = event.get("session")
            if not isinstance(update, dict):
                raise ValueError("Expected session settings")
            if self.config["omni_input_mode"] == "omni" and update.get("omni_input_mode") == "audio":
                self.video = None
                self.audio.clear()
                self.client.discard_pending_media()
                raise ValueError("Video stopped and input paused. Reconnect for audio-only mode.")
            config = self.config | {k: update[k] for k in ("instructions", "tools", "omni_input_mode") if k in update}
            self._init(config)
            if self._configured.is_set():
                if config != self.config:
                    raise ValueError("Reconnect to change Omni mode, instructions or tools")
                if self.video is None and update.get("omni_input_mode") == "omni":
                    self.audio.clear()
                    self.video = VideoBuffer(ttl=self._video_frame_ttl)
                if self._ready.is_set():
                    await self.emit("session.updated", session=self.config)
                return
            self.config = config
            if config["omni_input_mode"] == "omni":
                self.video = VideoBuffer(ttl=self._video_frame_ttl)
            self._configured.set()
        elif kind == "input_audio_buffer.append":
            if self.transport.kind != "websocket" or not isinstance(event.get("audio"), str):
                raise ValueError("Expected WebSocket base64 PCM16 audio")
            self.audio.append(base64.b64decode(event["audio"], validate=True))
        elif kind == "omni.video.frame":
            if self.video is None:
                raise ValueError("Video is not enabled for this session")
            self.video.update(event.get("image", event.get("jpeg")))
        elif kind == "conversation.item.create":
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") != "function_call_output":
                raise ValueError("Omni accepts function_call_output items only")
            self.client.send(self.tools.result(item.get("call_id"), item.get("output")))
            await self.emit("conversation.item.created", item={"id": _id("item"), **item})
        elif kind in ("response.cancel", "output_audio_buffer.clear"):
            self.transport.discard_pending_audio()
            if self._response:
                self._suppress = self._closing_unit is None
                await self._finish(cancelled=True)
            if self._playback_id:
                await self.emit("output_audio_buffer.cleared", response_id=self._playback_id)
                self._playback_id = None
        elif kind in ("response.create", "input_audio_buffer.commit", "conversation.item.truncate"):
            # Native decoding (including tool continuation) is driven only by input units.
            return
        else:
            raise ValueError("Unsupported Omni event")

    async def _upstream(self, event: Event) -> None:
        async with self._lock:
            kind = event["type"]
            if kind == "session.created":
                cfg = event.get("session_config", {})
                mode = self.config["omni_input_mode"]
                if (
                    cfg.get("input_mode", mode) != mode
                    or not cfg.get("generate_audio", True)
                    or cfg.get("unit_policy", {}).get("unit_sec", 1) != 1
                ):
                    raise ValueError("Incompatible Omni backend session")
                self._ready.set()
                await self.emit("session.updated", session=self.config)
            elif kind == "response.unit.metrics":
                await self.transport.send_event({**event, "event_id": _id("event")})
            elif kind == "response.tool_call.done":
                item = self.tools.register(event)
                if item:
                    await self._function(item)
            elif kind == "response.spoken.delta":
                await self._spoken(event)
            elif kind == "response.spoken.end" and event["reason"] in ("turn_eos", "listen"):
                unit = event["unit_index"]
                if unit < self._last_unit:
                    return
                if event["reason"] == "turn_eos":
                    self._ended_unit = unit
                if self._suppress:
                    self._suppress = False
                    self._closed_unit = unit
                elif self._response and self._closing_unit is None:
                    self._closing_unit = unit
                    self._drain_until = asyncio.get_running_loop().time() + DRAIN_SECONDS
            elif kind == "error":
                raise ConnectionError("Omni protocol error")
            # Slot boundaries, TTS padding, unit commits, non-spoken reasoning
            # and partial XML calls never terminate an assistant response.

    async def _begin(self) -> Event:
        if self._response is None:
            self._response = dict(
                id=_id("resp"), object="realtime.response", status="in_progress", output=[], output_modalities=["audio"]
            )
            await self.emit("response.created", response=self._response)
        return self._response

    async def _function(self, item: Event) -> None:
        response = await self._begin()
        context = dict(response_id=response["id"], output_index=len(response["output"]))
        response["output"].append(item)
        await self.emit(
            "response.output_item.added", **context, item={**item, "arguments": "", "status": "in_progress"}
        )
        await self.emit(
            "response.function_call_arguments.done",
            **context,
            item_id=item["id"],
            call_id=item["call_id"],
            name=item["name"],
            arguments=item["arguments"],
        )
        await self.emit("response.output_item.done", **context, item=item)
        if not self._message:
            await self._finish()

    async def _spoken(self, event: Event) -> None:
        unit = event["unit_index"]
        if self._suppress or unit <= self._closed_unit:
            return
        text, audio = protocol.spoken_delta(event)
        if not text and not audio:
            return
        if self._closing_unit is not None and unit > self._closing_unit:
            await self._finish()
        # A turn can end before its first audio-only delta arrives.
        if unit <= self._ended_unit and self._closing_unit is None:
            self._closing_unit = self._ended_unit
        if self._closing_unit is not None:
            self._drain_until = asyncio.get_running_loop().time() + DRAIN_SECONDS
        self._last_unit = max(self._last_unit, unit)
        response = await self._begin()
        context = dict(response_id=response["id"], output_index=0)
        if self._message is None:
            self._message = dict(
                id=_id("item"),
                object="realtime.item",
                type="message",
                role="assistant",
                status="in_progress",
                content=[],
            )
            response["output"].append(self._message)
            await self.emit("response.output_item.added", **context, item=self._message)
            await self.emit(
                "response.content_part.added",
                **context,
                item_id=self._message["id"],
                content_index=0,
                part=dict(type="audio", audio="", transcript=""),
            )
        context.update(item_id=self._message["id"], content_index=0)
        if text:
            self._transcript += text
            await self.emit("response.output_audio_transcript.delta", **context, delta=text)
        if audio:
            self._playback_id = response["id"]
            await self.transport.send_pcm24(pcm16(audio), dict(event_id=_id("event"), **context))

    async def _finish(self, cancelled: bool = False) -> None:
        response = self._response
        if not response:
            return
        if self._message:
            item = self._message
            context = dict(response_id=response["id"], output_index=0, content_index=0, item_id=item["id"])
            await self.emit("response.output_audio.done", **context)
            await self.emit("response.output_audio_transcript.done", **context, transcript=self._transcript)
            await self.emit(
                "response.content_part.done", **context, part=dict(type="audio", audio="", transcript=self._transcript)
            )
            item.update(
                status="incomplete" if cancelled else "completed",
                content=[dict(type="output_audio", transcript=self._transcript)],
            )
            await self.emit("response.output_item.done", response_id=response["id"], output_index=0, item=item)
            self._closed_unit = self._closing_unit if self._closing_unit is not None else self._last_unit
        response["status"] = "cancelled" if cancelled else "completed"
        await self.emit("response.done", response=response)
        self._message = self._response = None
        self._closing_unit = None
        self._drain_until = 0
        self._transcript = ""
