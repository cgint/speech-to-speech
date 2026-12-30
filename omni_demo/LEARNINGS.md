# MiniCPM-o 5.5 (`omni_demo`) — Learnings

*Verified 2026-12-30 on `sparkz` (DGX Spark GB10 `sm_121`), `tc-mb/llama.cpp-omni@93d0246`, `MiniCPM-o-5_5-Q4_K_M`.*

## Verified Runtime Limits & Protocol Gotchas
- **1 session/process (runtime, not weights):** `llama-omni-server` forces `n_parallel=1` and returns `session_limit_reached` on a 2nd `/backend` connection. Multi-session today requires multiple processes (~27.7 GiB each).
- **Use WS `/backend`, not HTTP `/v1/stream/*`:** Only `/backend` supports FC tool calls + streaming PCM/JPEG.
- **Never send `response.cancel` upstream:** Kills the session (`unexpected_message_type`). Barge-in = keep streaming mic + clear local playback.
- **No final-audio marker:** Trailing 24 kHz PCM arrives 76–240 ms after `turn_eos`; drain past `turn_eos`.
- **`tool_call_id` resets (`tc_000001`) per session:** Scope client dedup caches per call generation.
- **GB10 (`sm_121`) env:** Requires `MTMD_BACKEND_DEVICE=CUDA0` (avoids `audition.cpp` CPU fallback assert).

## Measured Single-Session Cost on `sparkz`
Source: `sparkz:/home/cgint/minicpm-o-5_5/logs/llama-omni-server.log` (idle/listening ticks, `n_ctx=131072`).

| Mode | Resident VRAM | LLM `n_past` growth (silent) | GPU time / 1s silent tick | Observed limit |
|---|---|---|---|---|
| **1fps Video (`has_vision=1`)** | ~27.7 GiB | ~87 tok/s (+ mRoPE cells) | ~180–210 ms | Hit `context_full` at unit 163 (~3–5 min) with `-c 16384`; raised to `-c 131072` |
| **Audio-only (`has_vision=0`)** | ~27.7 GiB | **20 tok/s** (`14` prefill + `3` spoken + `3` non-spoken) | **~121 ms** (`APM` 10 + `prefill` 25 + `fc` 86 ms) | — |

*Caveat:* Silent-tick timings exclude active TTS/Token2Wav synthesis (`tok_in=0`), Whisper rolling KV (`max_tokens=1500`), bridge/WS overhead, and multi-session contention.

## Fleet Placement (`sparky` vs `sparkz`)
- **`sparky` (skip):** `91 GiB` used + `6.4 GiB` swap (`29 GiB` available) running `:8001` + `:8002` — unsafe for a ~28 GiB real-time duplex process.
- **`sparkz` (use):** `88 GiB` available (`32 GiB` used), no GPU contention.

## Decision: Omni vs. Modular
- **Omni (`MiniCPM-o 5.5`):** Strong **1-on-1 personal seat** (always-on 1fps vision, native barge-in, async Canvas tools). Does **not** scale multi-user (1 session/process + continuous silent GPU/KV burn + fixed 35.9B-A3B Q4_K_M backbone).
- **Modular (`VAD → STT → Think/Act LLM → TTS`):** *Architectural note (not load-tested here):* Browser-local VAD (already in `demo/`) + optional browser-local STT/TTS reusing shared vLLM models (`sparky:8002` / `twins:8888`) and on-demand vision avoids silent GPU burn, scales better, and uses stronger LLMs. *(Built-in `speech-to-speech` `PipelineUnit` is still 1 unit/session; batched TTS requires an external batched server or browser-local TTS.)*
