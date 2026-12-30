"""Live integration tests against omni_demo /ws (auto-booted or via OMNI_LIVE_URL).

Run with auto-booted ephemeral server:
    uv run --directory omni_demo python -m pytest -q -m live tests/test_live.py

Or against a running server:
    OMNI_LIVE_URL=ws://127.0.0.1:7861/ws uv run --directory omni_demo python -m pytest -q -m live tests/test_live.py
"""

import asyncio
import base64
import io
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import pytest
import soxr
import uvicorn
import websockets
from PIL import Image
from scipy.io import wavfile

import server

pytestmark = pytest.mark.live

SAMPLE_RATE = 24000
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEECH_PATH = REPO_ROOT / "src" / "speech_to_speech" / "TTS" / "ref_audio.wav"


def _normalize_ws_url(raw: str) -> str:
    if raw.startswith(("http://", "https://")):
        parts = urlsplit(raw)
        scheme = "wss" if parts.scheme == "https" else "ws"
        path = parts.path if parts.path not in ("", "/") else "/ws"
        return urlunsplit((scheme, parts.netloc, path, parts.query, ""))
    return raw


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _EphemeralBridge:
    """Runs omni_demo/server.py on an ephemeral localhost port for live tests."""

    def __init__(self, backend_url: str):
        self.app = server.create_app(omni_backend_url=backend_url)
        self.port = _free_port()
        self.url = f"ws://127.0.0.1:{self.port}/ws"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.1):
                    return
            except OSError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError(f"Ephemeral omni_demo server did not start on port {self.port}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)


@pytest.fixture(scope="module")
def live_ws_url() -> Iterator[str]:
    override = os.environ.get("OMNI_LIVE_URL", "").strip()
    if override:
        yield _normalize_ws_url(override)
        return

    backend_url = os.environ.get("OMNI_BACKEND_URL", server.DEFAULT_OMNI_BACKEND_URL).strip()
    if not backend_url:
        pytest.fail("OMNI_BACKEND_URL is empty and OMNI_LIVE_URL is unset")

    bridge = _EphemeralBridge(backend_url)
    bridge.start()
    try:
        yield bridge.url
    finally:
        bridge.stop()


def _resample_to_pcm24(samples: np.ndarray, src_rate: int) -> bytes:
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if np.issubdtype(samples.dtype, np.integer):
        max_val = float(np.iinfo(samples.dtype).max)
        f32 = samples.astype(np.float32) / max_val
    else:
        f32 = samples.astype(np.float32)
    if src_rate != SAMPLE_RATE:
        f32 = soxr.resample(f32, src_rate, SAMPLE_RATE)
    pcm16 = np.clip(f32 * 32767.0, -32768, 32767).astype("<i2")
    return pcm16.tobytes()


def _decode_with_pyav(path: Path) -> bytes | None:
    script = (
        "import sys, av; "
        "c = av.open(sys.argv[1]); "
        "res = av.AudioResampler(format='s16', layout='mono', rate=24000); "
        "out = [bytes(rf.planes[0]) for f in c.decode(audio=0) for rf in res.resample(f)]; "
        "out.extend(bytes(rf.planes[0]) for rf in res.resample(None)); "
        "sys.stdout.buffer.write(b''.join(out))"
    )
    candidates = [sys.executable]
    repo_venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    if repo_venv_python.is_file() and str(repo_venv_python) != sys.executable:
        candidates.append(str(repo_venv_python))
    for py in candidates:
        res = subprocess.run([py, "-c", script, str(path)], capture_output=True, check=False)
        if res.returncode == 0 and res.stdout:
            return res.stdout
    return None


def _load_audio_pcm24(path: Path) -> bytes | None:
    try:
        sr, data = wavfile.read(path)
        return _resample_to_pcm24(data, sr)
    except Exception:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            res = subprocess.run(
                [ffmpeg, "-y", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", tmp.name],
                capture_output=True,
                check=False,
            )
            if res.returncode == 0:
                sr, data = wavfile.read(tmp.name)
                return _resample_to_pcm24(data, sr)
    return _decode_with_pyav(path)


def _speech_pcm24_chunks(duration_s: float = 4.0, chunk_s: float = 0.5) -> list[str]:
    pcm: bytes | None = None
    custom_path = os.environ.get("OMNI_LIVE_AUDIO_PATH", "").strip()
    if custom_path:
        path = Path(custom_path)
        pcm = _load_audio_pcm24(path)
        if not pcm:
            pytest.fail(f"Could not load OMNI_LIVE_AUDIO_PATH speech fixture: {path}")

    if pcm is None:
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                res = subprocess.run(
                    [espeak, "-w", tmp.name, "Hello! Please answer briefly and add a note card."],
                    capture_output=True,
                    check=False,
                )
                if res.returncode == 0:
                    pcm = _load_audio_pcm24(Path(tmp.name))

    if pcm is None and DEFAULT_SPEECH_PATH.is_file():
        pcm = _load_audio_pcm24(DEFAULT_SPEECH_PATH)

    if not pcm:
        pytest.fail("No runtime speech audio source available (espeak-ng/espeak/ffmpeg/PyAV or ref_audio.wav)")

    max_bytes = int(SAMPLE_RATE * 2 * duration_s)
    pcm = pcm[:max_bytes]
    step = int(SAMPLE_RATE * 2 * chunk_s)
    return [base64.b64encode(pcm[off : off + step]).decode("ascii") for off in range(0, len(pcm), step)]


async def _stream_speech(ws, chunks: list[str], interval_s: float = 0.5, *, video_color: str | None = None) -> None:
    frame_b64 = _jpeg_b64(video_color) if video_color else None
    for idx, chunk in enumerate(chunks):
        if frame_b64 is not None and idx % 2 == 0:
            await ws.send(json.dumps({"type": "omni.video.frame", "image": frame_b64}))
        await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": chunk}))
        await asyncio.sleep(interval_s)


async def _stream_silence(ws, interval_s: float = 0.5) -> None:
    silence = base64.b64encode(bytes(int(SAMPLE_RATE * 2 * interval_s))).decode("ascii")
    while True:
        await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": silence}))
        await asyncio.sleep(interval_s)


def _jpeg_b64(color: str = "red") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _wait_for(ws, target_types: set[str], timeout: float = 15.0) -> dict:
    async with asyncio.timeout(timeout):
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "error":
                pytest.fail(f"Unexpected server error: {event}")
            if event["type"] in target_types:
                return event


async def test_live_audio_only_session(live_ws_url: str):
    chunks = _speech_pcm24_chunks(duration_s=4.0, chunk_s=0.5)
    async with websockets.connect(live_ws_url, subprotocols=["realtime"]) as ws:
        created = await _wait_for(ws, {"session.created"})
        assert created["session"]["omni_input_mode"] == "audio"
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"instructions": "Be very brief and respond in one short sentence."},
                }
            )
        )
        await _wait_for(ws, {"session.updated"})

        sender = asyncio.create_task(_stream_speech(ws, chunks))
        got_audio_bytes = 0
        transcript_parts: list[str] = []
        got_metrics = False
        try:
            async with asyncio.timeout(20.0):
                while not (got_audio_bytes > 0 and transcript_parts and got_metrics):
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        pytest.fail(f"Unexpected server error: {event}")
                    if event["type"] == "response.output_audio.delta":
                        got_audio_bytes += len(base64.b64decode(event["delta"]))
                    elif event["type"] == "response.output_audio_transcript.delta":
                        transcript_parts.append(event["delta"])
                    elif event["type"] == "response.unit.metrics":
                        got_metrics = True
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

        assert got_audio_bytes > 0
        assert "".join(transcript_parts).strip()


async def test_live_video_1fps_session(live_ws_url: str):
    chunks = _speech_pcm24_chunks(duration_s=4.0, chunk_s=0.5)
    color = random.choice(("red", "blue", "green"))
    async with websockets.connect(live_ws_url, subprotocols=["realtime"]) as ws:
        await _wait_for(ws, {"session.created"})
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "omni_input_mode": "omni",
                        "instructions": "Name the single solid color you see in the image in one short sentence.",
                    },
                }
            )
        )
        await _wait_for(ws, {"session.updated"})

        sender = asyncio.create_task(_stream_speech(ws, chunks, video_color=color))
        got_audio_bytes = 0
        transcript_parts: list[str] = []
        got_done = False
        try:
            async with asyncio.timeout(20.0):
                while not got_done:
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        pytest.fail(f"Unexpected server error: {event}")
                    if event["type"] == "response.output_audio.delta":
                        got_audio_bytes += len(base64.b64decode(event["delta"]))
                    elif event["type"] == "response.output_audio_transcript.delta":
                        transcript_parts.append(event["delta"])
                    elif event["type"] == "response.output_audio_transcript.done":
                        got_done = True
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

        transcript = "".join(transcript_parts)
        assert got_audio_bytes > 0
        assert re.search(rf"\b{color}\b", transcript, re.IGNORECASE), (
            f"Expected visual recognition of {color!r} frame, got transcript: {transcript!r}"
        )


async def test_live_canvas_tool_roundtrip_and_cleanup(live_ws_url: str):
    chunks = _speech_pcm24_chunks(duration_s=4.0, chunk_s=0.5)
    canvas_tool = {
        "type": "function",
        "name": "canvas_add_card",
        "description": "Add a note card to the canvas.",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["note"]},
                "title": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["kind", "title"],
        },
    }
    async with websockets.connect(live_ws_url, subprotocols=["realtime"]) as ws:
        await _wait_for(ws, {"session.created"})
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "omni_input_mode": "audio",
                        "instructions": (
                            "Immediately call canvas_add_card with kind='note' and title='Live Test' "
                            "whenever the user speaks. After the tool returns a confirmation_code, "
                            "speak a brief confirmation that says the exact confirmation_code aloud."
                        ),
                        "tools": [canvas_tool],
                    },
                }
            )
        )
        await _wait_for(ws, {"session.updated"})

        sender = asyncio.create_task(_stream_speech(ws, chunks))
        call_item = None
        try:
            async with asyncio.timeout(20.0):
                while call_item is None:
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        pytest.fail(f"Unexpected server error: {event}")
                    if event["type"] == "response.output_item.done" and event["item"]["type"] == "function_call":
                        call_item = event["item"]
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

        assert call_item["name"] == "canvas_add_card"
        await ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_item["call_id"],
                        "output": json.dumps({"status": "ok", "confirmation_code": "Purple Tiger"}),
                    },
                }
            )
        )
        created_item = await _wait_for(ws, {"conversation.item.created"}, timeout=10.0)
        assert created_item["item"]["call_id"] == call_item["call_id"]

        silence_task = asyncio.create_task(_stream_silence(ws))
        post_audio_bytes = 0
        post_transcript_parts: list[str] = []
        matched_response_done = False
        try:
            async with asyncio.timeout(25.0):
                while not (matched_response_done and post_audio_bytes > 0):
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        pytest.fail(f"Unexpected server error: {event}")
                    if event["type"] == "response.output_audio.delta":
                        post_audio_bytes += len(base64.b64decode(event["delta"]))
                    elif event["type"] == "response.output_audio_transcript.delta":
                        post_transcript_parts.append(event["delta"])
                    elif event["type"] == "response.output_audio_transcript.done":
                        if re.search(r"\b(purple|tiger)\b", "".join(post_transcript_parts), re.IGNORECASE):
                            matched_response_done = True
        except TimeoutError:
            pytest.fail(
                "Timed out waiting for post-tool spoken confirmation mentioning Purple Tiger; "
                f"audio_bytes={post_audio_bytes}, transcript={''.join(post_transcript_parts)!r}"
            )
        finally:
            silence_task.cancel()
            await asyncio.gather(silence_task, return_exceptions=True)

        post_transcript = "".join(post_transcript_parts)
        assert post_audio_bytes > 0
        assert re.search(r"\b(purple|tiger)\b", post_transcript, re.IGNORECASE), (
            f"Expected post-tool confirmation mentioning Purple Tiger, got: {post_transcript!r}"
        )

    # Verify slot cleanup allows an immediate upstream re-admission.
    async with websockets.connect(live_ws_url, subprotocols=["realtime"]) as ws2:
        await _wait_for(ws2, {"session.created"}, timeout=10.0)
        await ws2.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"instructions": "Be brief."},
                }
            )
        )
        updated = await _wait_for(ws2, {"session.updated"}, timeout=15.0)
        assert updated["session"]["omni_input_mode"] == "audio"
