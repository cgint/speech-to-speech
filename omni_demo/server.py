"""Standalone FastAPI server for the MiniCPM-o full-duplex Omni demo."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from omni.session import OmniSession, WebSocketTransport
except ImportError:  # pragma: no cover - when imported as omni_demo.server
    from .omni.session import OmniSession, WebSocketTransport

logger = logging.getLogger("omni_demo.server")

DEFAULT_OMNI_BACKEND_URL = "ws://192.168.1.228:19095/backend"
SPARKZ_OMNI_BACKEND_URL = DEFAULT_OMNI_BACKEND_URL
LOCAL_OMNI_BACKEND_URL = "ws://127.0.0.1:19095/backend"
OMNI_BACKEND_PRESETS = {
    "sparkz": SPARKZ_OMNI_BACKEND_URL,
    "local": LOCAL_OMNI_BACKEND_URL,
}
SERPER_URL = "https://google.serper.dev/search"
MAX_RESULTS = 5
ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
LOCAL_VAD_ASSETS = {
    "bundle.min.js": ("@ricky0123/vad-web", "text/javascript"),
    "vad.worklet.bundle.min.js": ("@ricky0123/vad-web", "text/javascript"),
    "silero_vad_v6.onnx": ("@ricky0123/vad-web", "application/octet-stream"),
    "ort.wasm.min.js": ("onnxruntime-web", "text/javascript"),
    "ort-wasm-simd-threaded.mjs": ("onnxruntime-web", "text/javascript"),
    "ort-wasm-simd-threaded.wasm": ("onnxruntime-web", "application/wasm"),
}


class SearchRequest(BaseModel):
    query: str
    key: str | None = None


class _OmniSlot:
    """Single-session admission gate with serialized close teardown."""

    def __init__(self) -> None:
        self.active: OmniSession | None = None
        self._release_task: asyncio.Task[None] | None = None

    async def busy(self) -> bool:
        if self._release_task and not self._release_task.done():
            await asyncio.shield(self._release_task)
        return self.active is not None

    def release(self, session: OmniSession) -> asyncio.Task[None]:
        async def _cleanup() -> None:
            try:
                await session.close()
            finally:
                if self.active is session:
                    self.active = None

        if self._release_task is None or self._release_task.done():
            self._release_task = asyncio.create_task(_cleanup())
        return self._release_task

    async def shutdown(self) -> None:
        session = self.active
        if session is not None:
            await session.transport.close()
            await asyncio.shield(self.release(session))


def _error_event(error_type: str, message: str, *, code: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"type": error_type, "message": message}
    if code is not None:
        error["code"] = code
    return {"type": "error", "event_id": f"event_{uuid4().hex}", "error": error}


def resolve_backend_url(omni_backend_url: str | None = None) -> str:
    """Resolve an explicit URL, URL environment override, or named backend preset."""
    if omni_backend_url is not None:
        return omni_backend_url.strip()
    if "OMNI_BACKEND_URL" in os.environ:
        return os.environ["OMNI_BACKEND_URL"].strip()

    preset = os.environ.get("OMNI_BACKEND", "sparkz").strip().lower()
    if not preset:
        raise ValueError("OMNI_BACKEND is empty; expected 'sparkz' or 'local'")
    try:
        return OMNI_BACKEND_PRESETS[preset]
    except KeyError as exc:
        raise ValueError(f"Invalid OMNI_BACKEND {preset!r}; expected 'sparkz' or 'local'") from exc


def create_app(omni_backend_url: str | None = None) -> FastAPI:
    """Create the standalone Omni demo FastAPI application."""
    # Fail fast on invalid presets while retaining dynamic environment lookup below.
    resolve_backend_url(omni_backend_url)
    slot = _OmniSlot()

    def get_backend_url() -> str:
        return resolve_backend_url(omni_backend_url)

    def get_serper_key() -> str:
        return os.environ.get("SERPER_API_KEY", "").strip()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await slot.shutdown()

    application = FastAPI(title="omni-demo", lifespan=lifespan)
    application.state.omni_slot = slot

    @application.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "omni_backend_url": get_backend_url()}

    @application.get("/config")
    async def config() -> dict[str, Any]:
        return {
            "omniBackendConfigured": bool(get_backend_url()),
            "searchEnabled": bool(get_serper_key()),
            "defaultInputMode": "audio",
        }

    @application.post("/search")
    async def search(req: SearchRequest) -> JSONResponse:
        query = (req.query or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="Empty query.")

        key = (req.key or "").strip() or get_serper_key()
        if not key:
            raise HTTPException(status_code=503, detail="Search is not configured.")

        headers = {"X-API-KEY": key, "Content-Type": "application/json"}
        payload = {"q": query, "num": MAX_RESULTS}
        try:
            async with httpx.AsyncClient(timeout=12.0) as http:
                resp = await http.post(SERPER_URL, headers=headers, json=payload)
        except httpx.RequestError as exc:
            logger.warning("Serper unreachable: %r", exc)
            raise HTTPException(status_code=502, detail="Search provider unreachable.") from exc

        if resp.status_code != 200:
            body = resp.text[:300]
            logger.warning("Serper error %s: %s", resp.status_code, body)
            msg = None
            try:
                msg = resp.json().get("message")
            except Exception:
                pass
            detail = f"Search provider error ({resp.status_code})"
            if msg:
                detail += f": {msg}"
            raise HTTPException(status_code=502, detail=detail)

        data = resp.json()
        results = [
            {
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "url": item.get("link", ""),
            }
            for item in (data.get("organic") or [])[:MAX_RESULTS]
        ]

        box = data.get("answerBox") or {}
        answer = box.get("answer") or box.get("snippet") or None
        if not answer:
            kg = data.get("knowledgeGraph") or {}
            answer = kg.get("description") or None

        return JSONResponse({"query": query, "answer": answer, "results": results})

    @application.websocket("/ws")
    async def omni_ws(ws: WebSocket) -> None:
        subprotocol = "realtime" if "realtime" in ws.scope.get("subprotocols", []) else None
        await ws.accept(subprotocol=subprotocol)

        backend_url = get_backend_url()
        if not backend_url:
            await ws.send_json(
                _error_event(
                    "server_error",
                    "OMNI_BACKEND_URL is not configured",
                    code="omni_not_configured",
                )
            )
            await ws.close(code=1008, reason="Omni backend not configured")
            return

        if await slot.busy():
            await ws.send_json(
                _error_event(
                    "omni_busy",
                    "Omni session already in use",
                    code="omni_busy",
                )
            )
            await ws.close(code=1008, reason="Omni busy")
            return

        transport = WebSocketTransport(ws)
        session = OmniSession(backend_url, transport)
        slot.active = session
        try:
            await session.open()
            while True:
                try:
                    event = await transport.receive_event()
                except ValueError:
                    await session.emit(
                        "error",
                        error={"type": "invalid_request_error", "message": "Expected a JSON object"},
                    )
                    continue
                await session.handle(event)
        except WebSocketDisconnect:
            pass
        finally:
            await asyncio.shield(slot.release(session))

    @application.get("/vendor/local-vad/{filename}", include_in_schema=False)
    async def local_vad_asset(filename: str) -> FileResponse:
        asset = LOCAL_VAD_ASSETS.get(filename)
        if asset is None:
            raise HTTPException(status_code=404)
        package, media_type = asset
        bundled = ROOT_DIR / "vendor" / "local-vad" / filename
        installed = ROOT_DIR / "node_modules" / package / "dist" / filename
        path = bundled if bundled.is_file() else installed
        if not path.is_file():
            raise HTTPException(status_code=503, detail="Run npm ci in omni_demo/")
        return FileResponse(path, media_type=media_type)

    application.mount(
        "/static",
        StaticFiles(directory=STATIC_DIR, html=True, check_dir=False),
        name="static",
    )
    application.mount(
        "/",
        StaticFiles(directory=STATIC_DIR, html=True, check_dir=False),
        name="static-root",
    )
    return application


app = create_app()


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7861"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
