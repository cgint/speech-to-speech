# Standalone Omni Demo

Standalone FastAPI + WebSocket demo for the native MiniCPM-o full-duplex engine (`omni_demo/`), completely independent from the modular `speech_to_speech` pipeline.

## Side-by-Side Launch (Modular + Standalone Omni)

Run the modular demo on `:7860` and the standalone Omni demo on `:7861` concurrently from the repository root:

### 1. Modular Pipeline Demo (`:7860`)

```bash
# Terminal 1: start the modular Realtime server (listens on ws://127.0.0.1:8765/v1/realtime)
uv run speech-to-speech serve

# Terminal 2: start the modular web demo on :7860
export SPEECH_TO_SPEECH_URL=ws://127.0.0.1:8765/v1/realtime
uv run uvicorn --app-dir demo server:app --host 0.0.0.0 --port 7860
```

### 2. Standalone Omni Demo (`:7861`)

```bash
# Sync standalone Python environment
uv sync --directory omni_demo

# Install local Silero VAD / ONNX Runtime assets (required for local VAD in browser)
npm ci --prefix omni_demo

# Start the standalone Omni server on :7861
# sparkz is the default; use local for a server running on this MacBook
export OMNI_BACKEND=sparkz
# Or target the local upstream server instead:
# export OMNI_BACKEND=local
# Optional: explicit URL override (takes precedence over OMNI_BACKEND)
# export OMNI_BACKEND_URL=ws://192.168.1.228:19095/backend
# Optional: enable POST /search via Serper
export SERPER_API_KEY=...

uv run --directory omni_demo uvicorn server:app --host 0.0.0.0 --port 7861
# Or directly:
uv run --directory omni_demo python server.py
```

Open:
- Modular UI: <http://localhost:7860/>
- Standalone Omni UI: <http://localhost:7861/>

## Backend Selection

`OMNI_BACKEND` accepts two presets:

- `sparkz` (default): `ws://192.168.1.228:19095/backend`
- `local`: `ws://127.0.0.1:19095/backend`

`OMNI_BACKEND_URL` is an explicit override and takes precedence over `OMNI_BACKEND`; an explicitly empty value leaves the backend unconfigured. The `create_app(omni_backend_url=...)` argument likewise overrides environment settings. If `OMNI_BACKEND` is unset, `sparkz` is used. Invalid or empty `OMNI_BACKEND` values raise `ValueError` when the app is created; set a valid preset or an explicit `OMNI_BACKEND_URL` instead.

Selecting `local` only changes the upstream URL. It still requires an upstream `llama-omni-server` and the local MiniCPM-o model weights; this app does not start model inference itself.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OMNI_BACKEND` | `sparkz` | Backend preset: `sparkz` or `local` |
| `OMNI_BACKEND_URL` | unset | Explicit upstream `llama-omni-server` full-duplex WebSocket URL; overrides `OMNI_BACKEND` (empty disables the backend) |
| `SERPER_API_KEY` | unset | Optional Serper.dev API key enabling `POST /search` (returns `503` when unset) |
| `HOST` | `0.0.0.0` | Bind host when running `python server.py` |
| `PORT` | `7861` | Bind port when running `python server.py` |

## HTTP & WebSocket Endpoints

- `GET /health` → `{"status": "ok", "omni_backend_url": "..."}`
- `GET /config` → `{"omniBackendConfigured": true, "searchEnabled": false, "defaultInputMode": "audio"}`
- `POST /search` → `{"query": "...", "answer": "..." | null, "results": [{"title", "snippet", "url"}]}`
- `WS /ws` → Single-session full-duplex `OmniSession` bridge (rejects a 2nd concurrent caller with error `omni_busy`)

## Running Tests

```bash
# Unit & integration tests (offline, fake local /backend WS)
uv run --directory omni_demo python -m pytest -q tests -m "not live"

# Lint
uv run --directory omni_demo ruff check .

# Live integration tests (auto-boots against the OMNI_BACKEND preset or OMNI_BACKEND_URL override)
uv run --directory omni_demo python -m pytest -q -m live tests/test_live.py

# Or run against an already-running server via OMNI_LIVE_URL
OMNI_LIVE_URL=ws://127.0.0.1:7861/ws uv run --directory omni_demo python -m pytest -q -m live tests/test_live.py
```
