"""Loopback contracts with omni_demo/server.py and a scripted native /backend."""

import asyncio
import base64
import json
import socket
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

import server
from omni import media
from tests.test_omni_protocol import jpeg


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _ServerEnv:
    """Runs uvicorn on a local ephemeral port around an isolated FastAPI app."""

    def __init__(self, omni_backend_url: str):
        self.app = server.create_app(omni_backend_url=omni_backend_url)
        self.port = _free_port()
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        for _ in range(50):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.1):
                    return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("Server did not start in time")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)


class Backend:
    def __init__(self):
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()
        self.received: list[dict] = []
        self.ws = None

    async def serve(self, ws):
        assert (ws.request.path if hasattr(ws, "request") else ws.path) == "/backend"
        self.ws = ws
        async for message in ws:
            event = json.loads(message)
            self.received.append(event)
            self.inbox.put_nowait(event)
            if event["type"] == "session.init":
                await self.send(
                    "session.created",
                    session_id="native",
                    model_family="o5",
                    session_config={
                        "input_mode": event["payload"]["input_mode"],
                        "generate_audio": True,
                        "unit_policy": {"unit_sec": 1.0},
                    },
                )
            if event["type"] == "session.close":
                await self.send("session.closed", reason="client_closed")
                return

    async def receive(self, kind: str) -> dict:
        async with asyncio.timeout(4):
            while True:
                event = await self.inbox.get()
                if event["type"] == kind:
                    return event
                assert event["type"] == "input.append"

    async def send(self, kind: str, **data) -> None:
        await self.ws.send(json.dumps(dict(type=kind, **data)))

    async def speak(self, unit: int, text: str) -> None:
        await self.send("response.spoken.delta", unit_index=unit, steps=[{"kind": "text", "text": text}])

    async def audio(self, unit: int) -> None:
        data = np.full(4800, 0.25, dtype="<f4").tobytes()
        await self.send(
            "response.spoken.delta", unit_index=unit, sample_rate=24000, audio=base64.b64encode(data).decode()
        )


@pytest.fixture
async def backend():
    fake = Backend()
    async with websockets.serve(fake.serve, "127.0.0.1", 0) as listener:
        backend_url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}/backend"
        env = _ServerEnv(omni_backend_url=backend_url)
        await asyncio.to_thread(env.start)
        fake.url = f"ws://127.0.0.1:{env.port}/ws"
        fake.http = f"http://127.0.0.1:{env.port}"
        fake.app = env.app
        try:
            yield fake
        finally:
            await asyncio.to_thread(env.stop)
        assert env.app.state.omni_slot.active is None
        assert all(e["type"] in {"session.init", "input.append", "tool_result", "session.close"} for e in fake.received)


async def receive(ws, kind: str) -> dict:
    async with asyncio.timeout(4):
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == kind:
                return event
            assert event["type"] not in {"error", "response.done", "response.output_audio.delta"}, event["type"]


@asynccontextmanager
async def connected(backend: Backend, **config):
    async with websockets.connect(backend.url, subprotocols=["realtime"]) as ws:
        assert ws.subprotocol == "realtime"
        await receive(ws, "session.created")
        await ws.send(json.dumps(dict(type="session.update", session={"instructions": "hello", **config})))
        init = (await backend.receive("session.init"))["payload"]
        assert init["system"]["segments"] == [{"kind": "text", "text": "hello"}]
        assert init["input_mode"] == config.get("omni_input_mode", "audio")
        await receive(ws, "session.updated")
        yield ws
    await backend.receive("session.close")


def _assert_response_lifecycle(events: list[dict], *, expected_status: str) -> None:
    """Verify Realtime response ordering and item/part invariants."""
    added: dict[int, str] = {}
    done_status: dict[int, str] = {}
    part_open: set[int] = set()
    part_closed: set[int] = set()
    response_ids: set[str] = set()
    response_done = None

    for event in events:
        etype = event["type"]
        if etype == "response.done":
            assert response_done is None
            response_done = event
            continue
        assert response_done is None
        if etype == "response.created":
            response_ids.add(event["response"]["id"])
            continue
        if "output_index" not in event:
            continue
        index = event["output_index"]
        response_ids.add(event["response_id"])
        if etype == "response.output_item.added":
            assert index not in added
            added[index] = event["item"]["type"]
        elif etype == "response.content_part.added":
            assert index in added and index not in part_open
            part_open.add(index)
        elif etype == "response.content_part.done":
            assert index in part_open and index not in part_closed
            part_closed.add(index)
        elif etype in ("response.output_audio.delta", "response.output_audio_transcript.delta"):
            assert index in part_open and index not in part_closed
        elif etype == "response.output_item.done":
            if added[index] == "message":
                assert index in part_open and index in part_closed
            done_status[index] = event["item"]["status"]

    assert response_done is not None
    assert len(response_ids) == 1
    assert response_done["response"]["status"] == expected_status
    assert sorted(added) == list(range(len(added)))
    assert set(added) == set(done_status)
    assert len(response_done["response"]["output"]) == len(added)


def test_health_and_config_routes(monkeypatch):
    monkeypatch.delenv("OMNI_BACKEND", raising=False)
    monkeypatch.delenv("OMNI_BACKEND_URL", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    with TestClient(server.create_app()) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "omni_backend_url": "ws://192.168.1.228:19095/backend",
        }
        assert client.get("/config").json() == {
            "omniBackendConfigured": True,
            "searchEnabled": False,
            "defaultInputMode": "audio",
        }

    monkeypatch.setenv("OMNI_BACKEND_URL", "")
    monkeypatch.setenv("SERPER_API_KEY", "test-key")
    with TestClient(server.create_app()) as client:
        assert client.get("/health").json() == {"status": "ok", "omni_backend_url": ""}
        assert client.get("/config").json() == {
            "omniBackendConfigured": False,
            "searchEnabled": True,
            "defaultInputMode": "audio",
        }


def test_unconfigured_backend_rejected():
    with TestClient(server.create_app(omni_backend_url="")) as client:
        with client.websocket_connect("/ws") as ws:
            event = ws.receive_json()
            assert event["type"] == "error"
            assert event["error"]["code"] == "omni_not_configured"


def test_local_vad_asset_route():
    with TestClient(server.create_app()) as client:
        assert client.get("/vendor/local-vad/unknown.js").status_code == 404
        bundle = server.ROOT_DIR / "node_modules" / "@ricky0123" / "vad-web" / "dist" / "bundle.min.js"
        if bundle.is_file():
            resp = client.get("/vendor/local-vad/bundle.min.js")
            assert resp.status_code == 200
            assert "javascript" in resp.headers["content-type"]


async def test_default_session_silence(backend: Backend):
    async with websockets.connect(backend.url) as ws:
        await receive(ws, "session.created")
        assert (await backend.receive("session.init"))["payload"]["input_mode"] == "audio"
        unit = (await backend.receive("input.append"))["input"]
        assert base64.b64decode(unit["audio"]) == bytes(64000)
        assert unit["video_frames"] == []
    await backend.receive("session.close")


async def test_video_audio_and_muted_cadence(backend: Backend):
    async with connected(backend, omni_input_mode="omni") as ws:
        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg())))
        for _ in range(4):
            await ws.send(
                json.dumps(dict(type="input_audio_buffer.append", audio=base64.b64encode(b"\x00\x40" * 6000).decode()))
            )
        first = (await backend.receive("input.append"))["input"]
        start = asyncio.get_running_loop().time()
        second = (await backend.receive("input.append"))["input"]
        assert 0.7 < asyncio.get_running_loop().time() - start < 1.4
        assert first["video_frames"] == second["video_frames"] == [jpeg()]
        assert (first["input_id"], second["input_id"]) == ("1", "2")
        samples = np.frombuffer(base64.b64decode(first["audio"]), dtype="<f4")
        assert len(samples) == 16000 and samples.mean() == pytest.approx(0.5, abs=0.001)
        assert base64.b64decode(second["audio"]) == bytes(64000)


async def test_unauthorized_video_rejected(backend: Backend):
    async with connected(backend) as ws:
        await ws.send(json.dumps(dict(type="omni.video.frame", jpeg=jpeg())))
        await receive(ws, "error")
        assert (await backend.receive("input.append"))["input"]["video_frames"] == []


async def test_late_audio_after_eos_and_metrics(backend: Backend):
    async with connected(backend) as ws:
        await backend.speak(2, "Hi")
        created = await receive(ws, "response.created")
        text = await receive(ws, "response.output_audio_transcript.delta")
        assert text["delta"] == "Hi"
        await backend.send("response.spoken.end", unit_index=2, reason="slot_eos")
        await backend.send("response.spoken.end", unit_index=3, reason="turn_eos")
        await backend.send("response.unit.committed", unit_index=3)
        await backend.send("response.unit.metrics", unit_index=2, wall_clock_ms=250)
        assert (await receive(ws, "response.unit.metrics"))["wall_clock_ms"] == 250
        await asyncio.sleep(0.15)
        await backend.audio(3)
        delta = await receive(ws, "response.output_audio.delta")
        assert delta["response_id"] == created["response"]["id"]
        assert delta["item_id"] == text["item_id"]
        assert base64.b64decode(delta["delta"]) == b"\x00\x20" * 4800
        await asyncio.sleep(0.3)
        await backend.audio(3)
        assert (await receive(ws, "response.output_audio.delta"))["item_id"] == text["item_id"]
        await receive(ws, "response.output_audio.done")
        done = (await receive(ws, "response.done"))["response"]
        assert done["id"] == delta["response_id"] and done["status"] == "completed"
        assert done["output"][0]["content"][0]["transcript"] == "Hi"


async def test_function_call_roundtrip(backend: Backend):
    tools = [
        dict(type="function", name=name, parameters={"type": "object"}) for name in ["canvas_add_card", "web_search"]
    ]
    async with connected(backend, tools=tools) as ws:
        for index, tool in enumerate(tools):
            call_id = f"tc_{index}"
            await backend.send("response.tool_call.begin", tool_call_id=call_id, unit_index=index)
            await backend.send(
                "response.tool_call.delta", tool_call_id=call_id, unit_index=index, steps=[dict(kind="text", text="<")]
            )
            await backend.send(
                "response.tool_call.done",
                tool_call_id=call_id,
                unit_index=index,
                call=dict(name=tool["name"], arguments={"arg": "test"}),
            )
            args = await receive(ws, "response.function_call_arguments.done")
            item = (await receive(ws, "response.output_item.done"))["item"]
            assert item["type"] == "function_call" and item["call_id"] == call_id and item["name"] == tool["name"]
            assert json.loads(item["arguments"]) == {"arg": "test"} and args["item_id"] == item["id"]
            assert (await receive(ws, "response.done"))["response"]["output"] == [item]
            for cid in (call_id, call_id, "unknown"):
                output = dict(type="function_call_output", call_id=cid, output="ok")
                await ws.send(json.dumps(dict(type="conversation.item.create", item=output)))
            assert await backend.receive("tool_result") == dict(type="tool_result", tool_call_id=call_id, content="ok")
            await receive(ws, "error")
            await receive(ws, "error")
            await ws.send(json.dumps(dict(type="response.create")))
        await backend.receive("input.append")
    assert len([e for e in backend.received if e["type"] == "tool_result"]) == 2


@pytest.mark.parametrize("kind", ["response.cancel", "output_audio_buffer.clear"])
async def test_local_barge_in(backend: Backend, kind: str):
    async with connected(backend) as ws:
        await backend.speak(1, "stop")
        await backend.audio(1)
        await receive(ws, "response.output_audio.delta")
        await ws.send(json.dumps(dict(type=kind)))
        assert (await receive(ws, "response.done"))["response"]["status"] == "cancelled"
        await backend.audio(1)
        await backend.speak(2, "stale")
        await backend.send("response.spoken.end", unit_index=2, reason="turn_eos")
        await backend.audio(2)
        await ws.send(
            json.dumps(dict(type="input_audio_buffer.append", audio=base64.b64encode(b"\x00\x40" * 12000).decode()))
        )
        assert any(base64.b64decode((await backend.receive("input.append"))["input"]["audio"]))
        await backend.speak(4, "new")
        assert (await receive(ws, "response.output_audio_transcript.delta"))["delta"] == "new"
        await backend.audio(2)
        await backend.audio(4)
        await receive(ws, "response.output_audio.delta")
        await backend.send("response.unit.metrics", unit_index=4)
        await receive(ws, "response.unit.metrics")
    assert not any(e["type"] == "response.cancel" for e in backend.received)


async def test_single_session_admission_and_release(backend: Backend):
    async with connected(backend):
        async with websockets.connect(backend.url) as busy:
            err = await receive(busy, "error")
            assert err["error"]["type"] == "omni_busy"
            assert err["error"]["code"] == "omni_busy"
            await asyncio.wait_for(busy.wait_closed(), 3)
    async with connected(backend):
        pass


async def test_lifecycle_with_interleaved_function_and_cancellation(backend: Backend):
    async with connected(backend, tools=[{"type": "function", "name": "web_search"}]) as ws:
        await backend.speak(0, "Checking")
        await backend.send(
            "response.tool_call.done", unit_index=0, tool_call_id="call", call={"name": "web_search", "arguments": {}}
        )
        await backend.audio(0)
        events = []
        async with asyncio.timeout(4):
            while True:
                event = json.loads(await ws.recv())
                events.append(event)
                if event["type"] == "response.output_audio.delta":
                    await ws.send(json.dumps(dict(type="output_audio_buffer.clear")))
                if event["type"] == "output_audio_buffer.cleared":
                    break
        _assert_response_lifecycle(events[:-1], expected_status="cancelled")
        assert events[-1]["response_id"] == events[0]["response"]["id"]
        assert events[-2]["response"]["output_modalities"] == ["audio"]


async def test_eos_before_first_audio(backend: Backend):
    async with connected(backend) as ws:
        await backend.send("response.spoken.end", unit_index=1, reason="turn_eos")
        await backend.audio(1)
        await receive(ws, "response.output_audio.delta")
        assert (await receive(ws, "response.done"))["response"]["status"] == "completed"


async def test_video_revoke_stops_native_input(backend: Backend):
    async with connected(backend, omni_input_mode="omni") as ws:
        await ws.send(json.dumps(dict(type="omni.video.frame", jpeg=jpeg())))
        assert (await backend.receive("input.append"))["input"]["video_frames"] == [jpeg()]
        await ws.send(json.dumps(dict(type="session.update", session={"omni_input_mode": "audio"})))
        assert "reconnect" in (await receive(ws, "error"))["error"]["message"].lower()
        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg())))
        await receive(ws, "error")
        await asyncio.sleep(1.1)
        assert backend.inbox.empty()
        await ws.send(json.dumps(dict(type="session.update", session={"omni_input_mode": "omni"})))
        await receive(ws, "session.updated")
        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg("blue"))))
        assert (await backend.receive("input.append"))["input"]["video_frames"] == [jpeg("blue")]
    assert [event["type"] for event in backend.received] == [
        "session.init",
        "input.append",
        "input.append",
        "session.close",
    ]


async def test_audio_cannot_enable_video_in_place(backend: Backend):
    async with connected(backend) as ws:
        await ws.send(json.dumps(dict(type="session.update", session={"omni_input_mode": "omni"})))
        assert "reconnect" in (await receive(ws, "error"))["error"]["message"].lower()
        assert (await backend.receive("input.append"))["input"]["video_frames"] == []


async def test_backend_disconnect_releases_slot(backend: Backend):
    async with websockets.connect(backend.url) as ws:
        await receive(ws, "session.created")
        await ws.send(json.dumps(dict(type="session.update", session={})))
        await backend.receive("session.init")
        await receive(ws, "session.updated")
        await backend.ws.close()
        await receive(ws, "error")
        await asyncio.wait_for(ws.wait_closed(), 3)
    assert ws.close_code == 1011
    async with connected(backend):
        pass


async def test_upstream_connection_failure_closes_with_1011():
    env = _ServerEnv(omni_backend_url=f"ws://127.0.0.1:{_free_port()}/backend")
    await asyncio.to_thread(env.start)
    try:
        async with websockets.connect(f"ws://127.0.0.1:{env.port}/ws") as ws:
            await receive(ws, "session.created")
            await ws.send(json.dumps(dict(type="session.update", session={})))
            err = await receive(ws, "error")
            assert err["error"]["type"] == "server_error"
            await asyncio.wait_for(ws.wait_closed(), 3)
        assert ws.close_code == 1011
        assert env.app.state.omni_slot.active is None
    finally:
        await asyncio.to_thread(env.stop)


async def test_fatal_backend_error_closes_with_1011(backend: Backend):
    async with websockets.connect(backend.url) as ws:
        await receive(ws, "session.created")
        await ws.send(json.dumps(dict(type="session.update", session={})))
        await backend.receive("session.init")
        await receive(ws, "session.updated")
        await backend.send("error", message="fatal upstream failure")
        err = await receive(ws, "error")
        assert err["error"]["type"] == "server_error"
        await asyncio.wait_for(ws.wait_closed(), 3)
    assert ws.close_code == 1011
    await backend.receive("session.close")


async def test_backend_session_closed_context_full_surfaces_reason(backend: Backend):
    async with websockets.connect(backend.url) as ws:
        await receive(ws, "session.created")
        await ws.send(json.dumps(dict(type="session.update", session={})))
        await backend.receive("session.init")
        await receive(ws, "session.updated")
        await backend.send("session.closed", reason="context_full")
        err = await receive(ws, "error")
        assert err["error"]["type"] == "server_error"
        assert err["error"]["code"] == "context_full"
        assert "context window full" in err["error"]["message"].lower()
        await asyncio.wait_for(ws.wait_closed(), 3)
    assert ws.close_code == 1011
    async with connected(backend):
        pass


async def test_no_frame_no_invalid_native_unit(backend: Backend):
    async with connected(backend, omni_input_mode="omni") as ws:
        await ws.send(json.dumps(dict(type="omni.video.frame", image="invalid")))
        await receive(ws, "error")
        await asyncio.sleep(1.1)
        assert backend.inbox.empty()
        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg())))
        assert (await backend.receive("input.append"))["input"]["video_frames"] == [jpeg()]


def test_video_frame_buffer_freshness_ttl():
    now = [100.0]
    buf = media.VideoFrameBuffer(ttl=5.0, clock=lambda: now[0])
    assert not buf.ready
    assert not buf.stale

    buf.update(jpeg("red"))
    assert buf.ready
    assert not buf.stale
    assert buf.frames("omni") == [jpeg("red")]

    now[0] = 105.0
    assert buf.ready
    assert not buf.stale
    assert buf.frames("omni") == [jpeg("red")]

    now[0] = 105.01
    assert not buf.ready
    assert buf.stale
    assert buf.frames("audio") == []
    with pytest.raises(ValueError, match="stale"):
        buf.frames("omni")

    buf.update(jpeg("blue"))
    assert buf.ready
    assert not buf.stale
    assert buf.frames("omni") == [jpeg("blue")]


async def test_stale_video_frame_pauses_and_resumes_cleanly(backend: Backend, monkeypatch):
    monkeypatch.setattr(media, "DEFAULT_VIDEO_FRAME_TTL", 1.5)
    async with connected(backend, omni_input_mode="omni") as ws:
        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg("red"))))
        first = (await backend.receive("input.append"))["input"]
        assert first["input_id"] == "1"
        assert first["video_frames"] == [jpeg("red")]

        err = await receive(ws, "error")
        assert err["error"]["code"] == "video_frame_stale"

        await ws.send(
            json.dumps(dict(type="input_audio_buffer.append", audio=base64.b64encode(b"\x00\x40" * 6000).decode()))
        )
        await asyncio.sleep(1.15)
        assert backend.inbox.empty()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(ws.recv(), timeout=0.05)

        await ws.send(json.dumps(dict(type="omni.video.frame", image=jpeg("green"))))
        resumed = (await backend.receive("input.append"))["input"]
        assert resumed["input_id"] == "2"
        assert resumed["video_frames"] == [jpeg("green")]
        assert base64.b64decode(resumed["audio"]) == bytes(64000)

        err_again = await receive(ws, "error")
        assert err_again["error"]["code"] == "video_frame_stale"


async def test_cancel_during_tts_drain(backend: Backend):
    async with connected(backend) as ws:
        await backend.speak(1, "First")
        await backend.send("response.spoken.end", unit_index=1, reason="turn_eos")
        await backend.send("response.unit.metrics", unit_index=1)
        await receive(ws, "response.unit.metrics")
        await ws.send(json.dumps(dict(type="response.cancel")))
        assert (await receive(ws, "response.done"))["response"]["status"] == "cancelled"
        await backend.audio(1)
        await backend.speak(2, "Next")
        assert (await receive(ws, "response.output_audio_transcript.delta"))["delta"] == "Next"


async def test_ws_init_and_validation_failures_are_recoverable(backend: Backend):
    async with websockets.connect(backend.url) as ws:
        await receive(ws, "session.created")
        for invalid in [{"omni_input_mode": "camera"}, {"tools": "bad"}]:
            await ws.send(json.dumps(dict(type="session.update", session=invalid)))
            await receive(ws, "error")
        await ws.send(
            json.dumps(dict(type="session.update", session={"tools": [dict(type="function", name="canvas_add_card")]}))
        )
        init = (await backend.receive("session.init"))["payload"]
        assert init["system"]["tools"][0]["function"]["name"] == "canvas_add_card"
        await receive(ws, "session.updated")
        await ws.send(json.dumps(dict(type="input_audio_buffer.append", audio="A")))
        await receive(ws, "error")
        await ws.send(json.dumps(dict(type="session.update", session={"instructions": "change"})))
        await receive(ws, "error")
        await backend.receive("input.append")
    await backend.receive("session.close")
