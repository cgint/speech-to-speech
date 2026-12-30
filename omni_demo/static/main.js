// @ts-check
import { CanvasView } from "./canvas.js";
import { PlaybackLatency } from "./latency.js";
import { ToolExecutor, getActiveToolDefs } from "./tools.js";
import { LocalVad } from "./ws/local-vad.js";

const SAMPLE_RATE = 24_000;
const MIC_CHUNK_MS = 40;
const SPEAKING_OPEN_DB = -50;
const DEFAULT_INSTRUCTIONS = "You are a helpful, concise voice and vision assistant.";
const SNAPSHOT_DC_BUDGET_CHARS = 60_000;
const SNAPSHOT_LADDER = /** @type {[number, number][]} */ ([
  [768, 0.7],
  [768, 0.5],
  [640, 0.45],
  [512, 0.4],
  [448, 0.35],
  [384, 0.3],
]);

const $ = (selector) => /** @type {any} */ (document.querySelector(selector));

const statusBadge = $("#status-badge");
const configBanner = $("#config-banner");
const callBtn = /** @type {HTMLButtonElement} */ ($("#call-btn"));
const orbStateText = $("#orb-state-text");
const callActionBtn = /** @type {HTMLButtonElement} */ ($("#call-action-btn"));
const muteBtn = /** @type {HTMLButtonElement} */ ($("#mute-btn"));
const interruptBtn = /** @type {HTMLButtonElement} */ ($("#interrupt-btn"));
const statusDetail = $("#status-detail");
const micLevelFill = $("#mic-level-fill");
const camPreview = $("#cam-preview");
const camVideo = /** @type {HTMLVideoElement} */ ($("#cam-video"));
const camBadge = $("#cam-badge");
const cameraToggle = /** @type {HTMLInputElement} */ ($("#camera-toggle"));
const cameraHint = $("#camera-hint");
const webSearchToggle = /** @type {HTMLInputElement} */ ($("#web-search-toggle"));
const searchHint = $("#search-hint");
const localVadToggle = /** @type {HTMLInputElement} */ ($("#local-vad-toggle"));
const vadStatus = $("#vad-status");
const instructionsInput = /** @type {HTMLTextAreaElement} */ ($("#instructions-input"));
const latencyReadout = $("#latency-readout");
const metricsReadout = $("#metrics-readout");
const transcriptList = $("#transcript-list");
const clearTranscriptBtn = /** @type {HTMLButtonElement} */ ($("#clear-transcript-btn"));
const canvasMount = $("#canvas-panel");

const canvas = new CanvasView(canvasMount);
const latency = new PlaybackLatency();

const serverConfig = {
  omniBackendConfigured: false,
  searchEnabled: false,
  defaultInputMode: "audio",
};

const scopedCanvasCallId = (callId) => (callId ? `${callGen}:${callId}` : callId);

const toolExecutor = new ToolExecutor({
  canvas: {
    addCard: (args, callId) => canvas.addCard(args, scopedCanvasCallId(callId)),
    updateCard: (args, callId) => canvas.updateCard(args, scopedCanvasCallId(callId)),
    removeCard: (args, callId) => canvas.removeCard(args, scopedCanvasCallId(callId)),
  },
  isSearchEnabled: () => serverConfig.searchEnabled && webSearchToggle.checked,
});

/** @type {"idle" | "connecting" | "listening" | "user-speaking" | "processing" | "ai-speaking" | "error"} */
let appState = "idle";
let callGen = 0;
let callActive = false;
let sessionReady = false;
let micMuted = false;
/** @type {"audio" | "omni" | null} */
let activeInputMode = null;
let aiSpeaking = false;
let localSpeechActive = false;
let responseSeq = 0;
let currentResponseId = "";
/** @type {Set<string>} */
const cancelledResponseIds = new Set();
/** @type {{ message: string, fatal: boolean, at: number } | null} */
let lastWsError = null;

/** @type {WebSocket | null} */
let ws = null;
/** @type {AudioContext | null} */
let audioCtx = null;
/** @type {MediaStream | null} */
let micStream = null;
/** @type {MediaStreamAudioSourceNode | null} */
let micSource = null;
/** @type {AudioWorkletNode | null} */
let captureNode = null;
/** @type {AudioWorkletNode | null} */
let playbackNode = null;
/** @type {AnalyserNode | null} */
let outputAnalyser = null;
/** @type {GainNode | null} */
let outputGain = null;
/** @type {LocalVad | null} */
let localVad = null;
let latencyTimer = 0;
let videoTimer = 0;

/** @type {MediaStream | null} */
let cameraStream = null;
let cameraGeneration = 0;

/** @type {HTMLElement | null} */
let activeAssistantEntry = null;
let activeAssistantText = "";

const telemetry = {
  lastLatencyMs: /** @type {number | null} */ (null),
  lastLatencySource: "",
  lastUnitMetrics: /** @type {Record<string, unknown> | null} */ (null),
};

// Expose live state for automated comparison & inspection harnesses.
globalThis.__omniDemo = {
  getState: () => ({
    appState,
    callGen,
    callActive,
    sessionReady,
    activeInputMode,
    aiSpeaking,
    currentResponseId,
    cancelledResponseIds: [...cancelledResponseIds],
    ...telemetry,
  }),
  canvas,
  latency,
};

const STATE_LABELS = {
  idle: ["Idle", "Start"],
  connecting: ["Connecting…", "Wait…"],
  listening: ["Listening", "Live"],
  "user-speaking": ["User speaking", "Speaking"],
  processing: ["Processing", "Thinking"],
  "ai-speaking": ["AI speaking", "Playing"],
  error: ["Error", "Retry"],
};

function showBanner(message, kind = "warning") {
  configBanner.hidden = false;
  configBanner.textContent = message;
  configBanner.classList.toggle("error", kind === "error");
}

function clearBanner() {
  if (!serverConfig.omniBackendConfigured) {
    showBanner("Omni backend is not configured on the server (omniBackendConfigured: false).", "warning");
    return;
  }
  configBanner.hidden = true;
  configBanner.textContent = "";
  configBanner.classList.remove("error");
}

function syncActionButtons() {
  const active = callActive || appState === "connecting";
  callBtn.setAttribute("aria-pressed", String(active));
  callActionBtn.textContent = active ? "End Call" : "Start Call";
  callActionBtn.classList.toggle("active", active);
  muteBtn.disabled = !callActive;
  interruptBtn.disabled = !(callActive && aiSpeaking);
}

function setState(next, detail = "") {
  appState = next;
  const [pillLabel, orbLabel] = STATE_LABELS[next] || ["Idle", "Start"];
  statusBadge.textContent = pillLabel;
  statusBadge.className = `status-pill state-${next}`;
  callBtn.className = `orb-btn state-${next}`;
  orbStateText.textContent = orbLabel;

  syncActionButtons();

  if (detail) {
    statusDetail.textContent = detail;
    statusDetail.className = `status-detail${next === "error" ? " error" : ""}`;
  } else if (next === "idle") {
    statusDetail.textContent = "Tap Start Call to begin";
    statusDetail.className = "status-detail";
  }
}

function sendWs(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64Pcm16ToFloat32(base64) {
  const binary = atob(base64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) bytes[i] = binary.charCodeAt(i);
  const usable = len - (len % 2);
  const view = new DataView(bytes.buffer, 0, usable);
  const samples = new Float32Array(usable / 2);
  for (let i = 0; i < samples.length; i += 1) {
    const s = view.getInt16(i * 2, true);
    samples[i] = s < 0 ? s / 0x8000 : s / 0x7fff;
  }
  return samples;
}

// ── Transcript UI ──────────────────────────────────────────────────────────

function clearTranscript() {
  activeAssistantEntry = null;
  activeAssistantText = "";
  transcriptList.innerHTML = "";
  const empty = document.createElement("p");
  empty.className = "workspace-empty";
  empty.textContent = "Transcript and tool activity appear here during a call.";
  transcriptList.append(empty);
}

function removeTranscriptPlaceholder() {
  const empty = transcriptList.querySelector(".workspace-empty");
  if (empty) empty.remove();
}

function appendTranscriptEntry(role, label, text) {
  removeTranscriptPlaceholder();
  const entry = document.createElement("article");
  entry.className = `transcript-entry role-${role}`;
  const head = document.createElement("span");
  head.className = "transcript-role";
  head.textContent = label;
  const body = document.createElement("p");
  body.className = "transcript-text";
  body.textContent = text;
  entry.append(head, body);
  transcriptList.append(entry);
  transcriptList.scrollTop = transcriptList.scrollHeight;
  return entry;
}

function appendAssistantDelta(delta) {
  if (!delta) return;
  activeAssistantText += delta;
  if (!activeAssistantEntry) {
    activeAssistantEntry = appendTranscriptEntry("assistant", "Assistant", activeAssistantText);
  } else {
    const body = activeAssistantEntry.querySelector(".transcript-text");
    if (body) body.textContent = activeAssistantText;
    transcriptList.scrollTop = transcriptList.scrollHeight;
  }
}

function finalizeAssistantTranscript(finalText = "") {
  if (finalText && activeAssistantEntry) {
    const body = activeAssistantEntry.querySelector(".transcript-text");
    if (body) body.textContent = finalText;
  } else if (finalText && !activeAssistantEntry) {
    appendTranscriptEntry("assistant", "Assistant", finalText);
  }
  activeAssistantEntry = null;
  activeAssistantText = "";
}

clearTranscriptBtn.addEventListener("click", clearTranscript);

// ── Camera (Live 1fps Video, fixed per call) ──────────────────────────────

function hasLiveVideoTrack() {
  const track = cameraStream?.getVideoTracks()[0];
  return track?.readyState === "live" && track.enabled;
}

const DEFAULT_CAMERA_HINT =
  "Fixed per call. Turning Camera OFF or revoking permission mid-call ends the video call immediately.";

function syncCameraBadge() {
  const live = callActive && activeInputMode === "omni" && hasLiveVideoTrack();
  camBadge.textContent = live ? "Live 1fps" : "Camera ready";
  camBadge.classList.toggle("live", live);
}

function syncCameraHint() {
  if (callActive) {
    if (activeInputMode === "omni") {
      const track = cameraStream?.getVideoTracks()[0];
      cameraHint.textContent = track?.muted
        ? "Camera video track muted or stalled — video frames paused until resumed."
        : "Live 1fps video active.";
    } else if (cameraToggle.checked && hasLiveVideoTrack()) {
      cameraHint.textContent = "Audio-only call in progress — Live 1fps Video will activate on your next call.";
    } else {
      cameraHint.textContent = DEFAULT_CAMERA_HINT;
    }
    return;
  }
  cameraHint.textContent = cameraToggle.checked && hasLiveVideoTrack()
    ? "Camera ready. Next call will stream 1 fps video."
    : DEFAULT_CAMERA_HINT;
}

function stopVideoLoop() {
  if (videoTimer) {
    clearInterval(videoTimer);
    videoTimer = 0;
  }
}

function disableCameraStream() {
  cameraGeneration += 1;
  stopVideoLoop();
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
    cameraStream = null;
  }
  camVideo.srcObject = null;
  camPreview.hidden = true;
  syncCameraBadge();
}

async function enableCamera() {
  if (cameraStream && hasLiveVideoTrack()) return true;
  const gen = ++cameraGeneration;
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user" },
    audio: false,
  });
  if (gen !== cameraGeneration) {
    for (const track of stream.getTracks()) track.stop();
    return false;
  }
  cameraStream = stream;
  const [track] = stream.getVideoTracks();
  track.addEventListener("mute", () => {
    if (cameraStream !== stream) return;
    camBadge.textContent = "Camera muted";
    camBadge.classList.remove("live");
    cameraHint.textContent = "Camera video track muted or stalled — video frames paused until resumed.";
    if (callActive && activeInputMode === "omni") {
      showBanner("Camera video track muted or stalled — video frames paused.", "warning");
      statusDetail.textContent = "Camera muted/stalled — video degraded";
      statusDetail.className = "status-detail error";
    }
  });
  track.addEventListener("unmute", () => {
    if (cameraStream !== stream) return;
    syncCameraBadge();
    syncCameraHint();
    if (callActive && activeInputMode === "omni") {
      clearBanner();
      if (appState === "listening") {
        setState("listening", "Connected (Live 1fps Video)");
      }
    }
  });
  track.addEventListener("ended", () => {
    if (cameraStream === stream) {
      void turnCameraOff("Camera disconnected or permission revoked", { degraded: true });
    }
  }, { once: true });
  camVideo.srcObject = stream;
  try { await camVideo.play(); } catch { /* autoplay muted */ }
  if (cameraStream !== stream) return false;
  camPreview.hidden = false;
  syncCameraBadge();
  return true;
}

async function turnCameraOff(reason = "Camera turned off — video call ended", { degraded = false } = {}) {
  disableCameraStream();
  cameraToggle.checked = false;
  if (callActive && activeInputMode === "omni") {
    await stopCall({
      nextState: degraded ? "error" : "idle",
      detail: reason,
      preserveBanner: degraded ? reason : "",
      cameraHintText: `${reason}. Start a new call for audio only.`,
    });
  } else {
    if (degraded) {
      cameraHint.textContent = `${reason}. Re-enable camera to resume video.`;
      showBanner(reason, "warning");
    } else {
      syncCameraHint();
    }
  }
}

function captureJpegBase64() {
  const track = cameraStream?.getVideoTracks()[0];
  if (!track || track.readyState !== "live" || !track.enabled || track.muted) return null;
  if (camVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !camVideo.videoWidth) return null;

  const vw = camVideo.videoWidth;
  const vh = camVideo.videoHeight;
  const encode = (maxEdge, quality) => {
    const scale = Math.min(1, maxEdge / Math.max(vw, vh));
    const w = Math.max(1, Math.round(vw * scale));
    const h = Math.max(1, Math.round(vh * scale));
    const offscreen = document.createElement("canvas");
    offscreen.width = w;
    offscreen.height = h;
    const ctx = offscreen.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(camVideo, 0, 0, w, h);
    return offscreen.toDataURL("image/jpeg", quality);
  };

  for (const [edge, quality] of SNAPSHOT_LADDER) {
    const dataUrl = encode(edge, quality);
    if (!dataUrl) return null;
    if (dataUrl.length <= SNAPSHOT_DC_BUDGET_CHARS) {
      return dataUrl.split(",")[1] || null;
    }
  }
  return null;
}

function sendVideoFrameIfLive(gen = callGen) {
  if (gen !== callGen || !callActive || !sessionReady || activeInputMode !== "omni" || !ws || ws.readyState !== WebSocket.OPEN) {
    return;
  }
  const image = captureJpegBase64();
  if (image) {
    sendWs({ type: "omni.video.frame", image });
  }
}

function startVideoLoop(gen = callGen) {
  stopVideoLoop();
  if (gen !== callGen || activeInputMode !== "omni") return;
  sendVideoFrameIfLive(gen);
  videoTimer = window.setInterval(() => sendVideoFrameIfLive(gen), 1000);
  syncCameraBadge();
}

cameraToggle.addEventListener("change", async () => {
  if (cameraToggle.checked) {
    try {
      const ok = await enableCamera();
      if (!ok) {
        cameraToggle.checked = false;
        syncCameraHint();
        return;
      }
      syncCameraHint();
    } catch (err) {
      cameraToggle.checked = false;
      const msg = err instanceof Error ? err.message : String(err);
      cameraHint.textContent = `Camera unavailable: ${msg}`;
    }
  } else {
    await turnCameraOff();
  }
});

async function watchCameraPermission() {
  try {
    const status = await navigator.permissions?.query?.({ name: /** @type {any} */ ("camera") });
    if (!status) return;
    status.addEventListener("change", () => {
      if (status.state === "denied" && (cameraStream || cameraToggle.checked)) {
        void turnCameraOff("Camera permission revoked — video call ended");
      }
    });
  } catch {
    // Permissions API for camera is optional across browsers.
  }
}

// ── Config Loading ────────────────────────────────────────────────────────

async function loadConfig() {
  try {
    const res = await fetch("/config");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const cfg = await res.json();
    serverConfig.omniBackendConfigured = Boolean(cfg.omniBackendConfigured);
    serverConfig.searchEnabled = Boolean(cfg.searchEnabled);
    serverConfig.defaultInputMode = cfg.defaultInputMode || "audio";
  } catch (err) {
    console.warn("[omni] Failed to fetch /config:", err);
  }

  if (!serverConfig.omniBackendConfigured) {
    showBanner("Omni backend is not configured on the server (omniBackendConfigured: false).", "warning");
  } else {
    clearBanner();
  }

  if (!serverConfig.searchEnabled) {
    webSearchToggle.checked = false;
    webSearchToggle.disabled = true;
    searchHint.textContent = "Unavailable (/config searchEnabled: false).";
  } else {
    webSearchToggle.disabled = false;
    searchHint.textContent = "Enabled via server /search proxy (applies on next call).";
  }
}

// ── Local VAD, Barge-In & Playback Latency ────────────────────────────────

function interruptPlayback() {
  if (!callActive) return;
  if (currentResponseId) {
    cancelledResponseIds.add(currentResponseId);
    currentResponseId = "";
  }
  playbackNode?.port.postMessage({ kind: "clear" });
  aiSpeaking = false;
  latency.reset();
  finalizeAssistantTranscript();
  sendWs({ type: "output_audio_buffer.clear" });
  if (localSpeechActive) {
    setState("user-speaking", "Listening (local VAD)");
  } else if (sessionReady) {
    setState("listening", activeInputMode === "omni" ? "Connected (Live 1fps Video)" : "Connected (Audio only)");
  } else {
    syncActionButtons();
  }
}

function handleLocalSpeech(active) {
  const wasSpeaking = localSpeechActive;
  localSpeechActive = active && callActive && !micMuted && localVadToggle.checked;

  if (outputGain && audioCtx) {
    const now = audioCtx.currentTime;
    outputGain.gain.cancelScheduledValues(now);
    outputGain.gain.setTargetAtTime(localSpeechActive ? 0.25 : 1, now, 0.005);
  }

  if (localSpeechActive) {
    latency.reset();
    if (aiSpeaking || currentResponseId) {
      interruptPlayback();
    } else if (callActive) {
      setState("user-speaking", "Listening (local VAD)");
    }
  } else if (wasSpeaking && callActive) {
    latency.speechEnded("local");
    if (appState === "user-speaking") setState("listening", "Waiting for response…");
  }
}

function pollPlaybackLatency() {
  if (!outputAnalyser || !latency.responseId) return;
  const buf = new Uint8Array(outputAnalyser.fftSize);
  outputAnalyser.getByteTimeDomainData(buf);
  let sum = 0;
  for (const v of buf) {
    const sample = (v - 128) / 128;
    sum += sample * sample;
  }
  const rms = Math.sqrt(sum / buf.length);
  if (rms <= Math.pow(10, SPEAKING_OPEN_DB / 20)) return;

  const result = latency.audible();
  if (!result) return;
  telemetry.lastLatencyMs = result.elapsedMs;
  telemetry.lastLatencySource = result.source;
  latencyReadout.textContent = `${Math.round(result.elapsedMs)} ms (${result.source})`;
  window.dispatchEvent(new CustomEvent("omni-playback-latency", { detail: result }));
}

function renderUnitMetrics(event) {
  telemetry.lastUnitMetrics = event;
  const parts = [];
  if (typeof event.unit_index === "number") parts.push(`unit=${event.unit_index}`);
  for (const key of ["wall_clock_ms", "ttft_ms", "ttfa_ms", "rtf", "tokens", "audio_ms"]) {
    if (event[key] !== undefined && event[key] !== null) {
      const val = typeof event[key] === "number" ? Number(event[key].toFixed(2)) : event[key];
      parts.push(`${key}=${val}`);
    }
  }
  metricsReadout.textContent = parts.length ? parts.join(" · ") : JSON.stringify(event);
}

// ── Server Event Dispatch ─────────────────────────────────────────────────

async function handleServerEvent(event, gen = callGen) {
  if (gen !== callGen) return;
  const type = event?.type;
  if (typeof type !== "string") return;

  switch (type) {
    case "session.created":
      break;

    case "session.updated":
      if (callActive) {
        sessionReady = true;
        syncCameraHint();
        setState("listening", activeInputMode === "omni" ? "Connected (Live 1fps Video)" : "Connected (Audio only)");
        if (activeInputMode === "omni") startVideoLoop(gen);
      }
      break;

    case "conversation.item.input_audio_transcription.completed":
      if (typeof event.transcript === "string" && event.transcript.trim()) {
        appendTranscriptEntry("user", "User", event.transcript.trim());
      }
      break;

    case "response.created": {
      const nextId = event.response?.id || `resp-${++responseSeq}`;
      if (cancelledResponseIds.has(nextId)) break;
      currentResponseId = nextId;
      latency.responseStarted(currentResponseId);
      if (callActive && (appState === "listening" || appState === "user-speaking")) {
        setState("processing", "Generating response…");
      }
      break;
    }

    case "response.output_audio.delta":
    case "response.audio.delta": {
      if (!callActive || !playbackNode || typeof event.delta !== "string" || !event.delta) break;
      const respId = event.response_id || currentResponseId || `resp-${++responseSeq}`;
      if (cancelledResponseIds.has(respId)) break;
      currentResponseId = respId;
      if (latency.source && !latency.responseId) latency.responseStarted(respId);
      const samples = base64Pcm16ToFloat32(event.delta);
      playbackNode.port.postMessage(
        { kind: "audio", samples, key: event.item_id || respId },
        [samples.buffer],
      );
      aiSpeaking = true;
      setState("ai-speaking", "Assistant speaking");
      break;
    }

    case "response.output_audio_transcript.delta":
    case "response.audio_transcript.delta": {
      const respId = event.response_id || currentResponseId;
      if (respId && cancelledResponseIds.has(respId)) break;
      if (typeof event.delta === "string") appendAssistantDelta(event.delta);
      break;
    }

    case "response.output_audio_transcript.done":
    case "response.audio_transcript.done": {
      const respId = event.response_id || currentResponseId;
      if (respId && cancelledResponseIds.has(respId)) break;
      finalizeAssistantTranscript(typeof event.transcript === "string" ? event.transcript : "");
      break;
    }

    case "response.output_item.done":
    case "response.function_call_arguments.done": {
      const outcome = await toolExecutor.handleServerEvent(event);
      if (gen !== callGen || !callActive) return;
      if (outcome && !outcome.duplicate) {
        appendTranscriptEntry("tool", `Tool · ${outcome.name}`, `${outcome.arguments || "{}"}\n→ ${outcome.output}`);
        if (outcome.callId) {
          sendWs({
            type: "conversation.item.create",
            item: {
              type: "function_call_output",
              call_id: outcome.callId,
              output: outcome.output,
            },
          });
        }
      }
      break;
    }

    case "response.done": {
      const respId = event.response?.id || event.response_id || currentResponseId;
      const wasCancelled = respId ? cancelledResponseIds.delete(respId) : false;
      if (!wasCancelled) finalizeAssistantTranscript();
      if (!respId || respId === currentResponseId) currentResponseId = "";
      if (callActive && !aiSpeaking && appState === "processing") {
        setState("listening", activeInputMode === "omni" ? "Connected (Live 1fps Video)" : "Connected (Audio only)");
      }
      break;
    }

    case "response.unit.metrics":
      renderUnitMetrics(event);
      break;

    case "error": {
      const errType = typeof event.error?.type === "string" ? event.error.type : "";
      const errCode = typeof event.error?.code === "string" ? event.error.code : "";
      const msg = event.error?.message || "Server error";
      const isVideoStale =
        errCode === "video_frame_stale"
        || errType === "video_frame_stale"
        || msg.includes("video_frame_stale");

      appendTranscriptEntry("tool", "Server Error", msg);

      if (isVideoStale) {
        camBadge.textContent = "Video stale";
        camBadge.classList.remove("live");
        cameraHint.textContent = `Degraded video (${msg}) — camera frames are stale.`;
        showBanner(`Degraded video: ${msg}`, "warning");
        statusDetail.textContent = msg;
        statusDetail.className = "status-detail error";
        lastWsError = { message: msg, fatal: false, at: performance.now() };
      } else {
        const fatal = !sessionReady
          || errType === "server_error"
          || errType === "omni_busy"
          || errCode === "omni_not_configured"
          || errCode === "omni_busy";
        lastWsError = { message: msg, fatal, at: performance.now() };
        showBanner(msg, "error");
        statusDetail.textContent = msg;
        statusDetail.className = "status-detail error";
      }
      break;
    }
  }
}

// ── Call Lifecycle ────────────────────────────────────────────────────────

function disposeAudioResources({ ctx, stream, nodes }) {
  for (const node of nodes) {
    try { node?.disconnect(); } catch { /* ignore */ }
  }
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
  }
  if (ctx) {
    void ctx.close().catch(() => {});
  }
}

async function startCall() {
  if (callActive || appState === "connecting") return;

  const gen = ++callGen;
  clearBanner();
  lastWsError = null;
  sessionReady = false;
  cancelledResponseIds.clear();
  setState("connecting", "Initializing audio & permissions…");
  canvas.calls.clear();
  toolExecutor.reset();
  latency.reset();
  activeAssistantEntry = null;
  activeAssistantText = "";
  telemetry.lastLatencyMs = null;
  telemetry.lastLatencySource = "";
  latencyReadout.textContent = "—";
  metricsReadout.textContent = "—";

  const Ctx = globalThis.AudioContext || /** @type {any} */ (globalThis).webkitAudioContext;
  /** @type {AudioContext | null} */
  let localCtx = new Ctx({ latencyHint: "interactive" });
  if (localCtx.state === "suspended") {
    void localCtx.resume().catch(() => {});
  }
  /** @type {MediaStream | null} */
  let localMicStream = null;
  /** @type {WebSocket | null} */
  let localWs = null;
  /** @type {AudioNode[]} */
  const localNodes = [];

  try {
    localMicStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });
    if (gen !== callGen) {
      disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
      return;
    }

    if (cameraToggle.checked && !hasLiveVideoTrack()) {
      try {
        await enableCamera();
      } catch (camErr) {
        if (gen === callGen) {
          cameraToggle.checked = false;
          cameraHint.textContent = `Camera unavailable: ${camErr instanceof Error ? camErr.message : String(camErr)}`;
        }
      }
      if (gen !== callGen) {
        disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
        return;
      }
    }

    const mode = cameraToggle.checked && hasLiveVideoTrack() ? "omni" : "audio";

    await localCtx.audioWorklet.addModule(new URL("./worklets/mic-capture.js", import.meta.url).href);
    if (gen !== callGen) {
      disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
      return;
    }
    await localCtx.audioWorklet.addModule(new URL("./worklets/audio-playback.js", import.meta.url).href);
    if (gen !== callGen) {
      disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
      return;
    }

    const localOutputGain = localCtx.createGain();
    localOutputGain.connect(localCtx.destination);
    localNodes.push(localOutputGain);

    const localOutputAnalyser = localCtx.createAnalyser();
    localOutputAnalyser.fftSize = 256;
    localOutputAnalyser.smoothingTimeConstant = 0.3;
    localOutputAnalyser.connect(localOutputGain);
    localNodes.push(localOutputAnalyser);

    const localPlaybackNode = new AudioWorkletNode(localCtx, "audio-playback", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    localPlaybackNode.port.postMessage({ kind: "config", inputRate: SAMPLE_RATE });
    localPlaybackNode.port.onmessage = (event) => {
      if (gen !== callGen) return;
      if (event.data?.kind === "underrun") {
        aiSpeaking = false;
        syncActionButtons();
        if (callActive && appState === "ai-speaking") {
          setState("listening", activeInputMode === "omni" ? "Connected (Live 1fps Video)" : "Connected (Audio only)");
        }
      }
    };
    localPlaybackNode.connect(localOutputAnalyser);
    localNodes.push(localPlaybackNode);

    const localMicSource = localCtx.createMediaStreamSource(localMicStream);
    localNodes.push(localMicSource);
    const localCaptureNode = new AudioWorkletNode(localCtx, "mic-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
      processorOptions: {
        chunkMs: MIC_CHUNK_MS,
        targetRate: SAMPLE_RATE,
        version: "omni-1",
      },
    });
    localCaptureNode.port.onmessage = (event) => {
      if (gen !== callGen) return;
      if (event.data instanceof ArrayBuffer) {
        if (callActive && !micMuted && ws && ws.readyState === WebSocket.OPEN) {
          sendWs({
            type: "input_audio_buffer.append",
            audio: arrayBufferToBase64(event.data),
          });
        }
      } else if (event.data?.kind === "level") {
        const pct = Math.min(100, Math.max(0, Math.round(event.data.rms * 350)));
        micLevelFill.style.width = `${pct}%`;
      }
    };
    localMicSource.connect(localCaptureNode);
    localNodes.push(localCaptureNode);

    audioCtx = localCtx;
    micStream = localMicStream;
    outputGain = localOutputGain;
    outputAnalyser = localOutputAnalyser;
    playbackNode = localPlaybackNode;
    micSource = localMicSource;
    captureNode = localCaptureNode;
    activeInputMode = mode;

    const wsUrl = new URL("/ws", location.href);
    wsUrl.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    localWs = new WebSocket(wsUrl.href);
    ws = localWs;

    const onMessage = (msg) => {
      if (gen !== callGen) return;
      try {
        const parsed = JSON.parse(String(msg.data));
        void handleServerEvent(parsed, gen);
      } catch (err) {
        console.warn("[omni] Invalid server JSON:", err);
      }
    };

    const onSocketClose = (ev) => {
      if (gen !== callGen) return;
      const recentError = lastWsError && (lastWsError.fatal || performance.now() - lastWsError.at < 2000)
        ? lastWsError.message
        : "";
      const abnormal = ev.code !== 1000 || Boolean(recentError);
      if (abnormal) {
        const detail = recentError || ev.reason || `Disconnected (${ev.code})`;
        void stopCall({ nextState: "error", detail, preserveBanner: detail });
      } else {
        void stopCall({ nextState: "idle", detail: ev.reason || "Call ended" });
      }
    };

    const onSocketError = () => {
      if (gen !== callGen) return;
      const detail = lastWsError?.message || "WebSocket transport error";
      void stopCall({ nextState: "error", detail, preserveBanner: detail });
    };

    await new Promise((resolve, reject) => {
      const sock = localWs;
      if (!sock) { reject(new Error("WebSocket unavailable")); return; }
      const cleanup = () => {
        sock.removeEventListener("open", onOpen);
        sock.removeEventListener("error", onErr);
        sock.removeEventListener("close", onClose);
      };
      const onOpen = () => {
        cleanup();
        if (gen === callGen) {
          callActive = true;
          micMuted = false;
          muteBtn.classList.remove("muted");
          muteBtn.textContent = "Mute";
          muteBtn.setAttribute("aria-pressed", "false");
          syncCameraHint();
          sock.addEventListener("message", onMessage);
          sock.addEventListener("close", onSocketClose);
          sock.addEventListener("error", onSocketError);
        }
        resolve(undefined);
      };
      const onErr = () => {
        cleanup();
        reject(new Error("WebSocket connection failed"));
      };
      const onClose = () => {
        cleanup();
        reject(new Error("WebSocket closed before open"));
      };
      sock.addEventListener("open", onOpen, { once: true });
      sock.addEventListener("error", onErr, { once: true });
      sock.addEventListener("close", onClose, { once: true });
    });

    if (gen !== callGen) {
      if (localWs.readyState === WebSocket.OPEN || localWs.readyState === WebSocket.CONNECTING) {
        try { localWs.close(1000, "Stale call cancelled"); } catch { /* ignore */ }
      }
      disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
      return;
    }

    sendWs({
      type: "session.update",
      session: {
        instructions: instructionsInput.value.trim() || DEFAULT_INSTRUCTIONS,
        tools: getActiveToolDefs({
          searchEnabled: serverConfig.searchEnabled,
          webSearchEnabled: webSearchToggle.checked,
        }),
        omni_input_mode: activeInputMode,
      },
    });

    setState("connecting", "Connecting…");

    latencyTimer = window.setInterval(() => {
      if (gen === callGen) pollPlaybackLatency();
    }, 16);

    if (localVadToggle.checked) {
      const vadInstance = new LocalVad({
        audioContext: localCtx,
        stream: localMicStream,
        isEnabled: () => gen === callGen && callActive && !micMuted && localVadToggle.checked,
        onChange: (active) => {
          if (gen === callGen) handleLocalSpeech(active);
        },
      });
      localVad = vadInstance;
      vadStatus.textContent = "Starting local Silero VAD…";
      void vadInstance.start().then(() => {
        if (gen !== callGen || localVad !== vadInstance) {
          void vadInstance.close();
          return;
        }
        if (vadInstance.instance) {
          vadStatus.textContent = "Local Silero VAD active";
        } else {
          vadStatus.textContent = "Local VAD unavailable — auto barge-in and local latency disabled; use Interrupt button";
        }
      });
    } else {
      vadStatus.textContent = "Local VAD disabled — auto barge-in and local latency disabled; use Interrupt button";
    }
  } catch (err) {
    if (gen !== callGen) {
      if (localWs && (localWs.readyState === WebSocket.OPEN || localWs.readyState === WebSocket.CONNECTING)) {
        try { localWs.close(1000, "Stale call failed"); } catch { /* ignore */ }
      }
      disposeAudioResources({ ctx: localCtx, stream: localMicStream, nodes: localNodes });
      return;
    }
    const message = err instanceof Error ? err.message : String(err);
    await stopCall({ nextState: "error", detail: message, preserveBanner: message });
  }
}

async function stopCall({ nextState = "idle", detail = "", preserveBanner = "", cameraHintText = "" } = {}) {
  callGen += 1;
  callActive = false;
  sessionReady = false;
  aiSpeaking = false;
  localSpeechActive = false;
  currentResponseId = "";
  cancelledResponseIds.clear();
  lastWsError = null;
  stopVideoLoop();
  clearInterval(latencyTimer);
  latencyTimer = 0;
  latency.reset();
  finalizeAssistantTranscript();

  const currentWs = ws;
  ws = null;
  if (currentWs && (currentWs.readyState === WebSocket.OPEN || currentWs.readyState === WebSocket.CONNECTING)) {
    try { currentWs.close(1000, "Client ended call"); } catch { /* ignore */ }
  }

  const currentVad = localVad;
  localVad = null;

  for (const node of [captureNode, playbackNode, micSource, outputAnalyser, outputGain]) {
    try { node?.disconnect(); } catch { /* ignore */ }
  }
  captureNode = null;
  playbackNode = null;
  micSource = null;
  outputAnalyser = null;
  outputGain = null;

  if (micStream) {
    for (const track of micStream.getTracks()) track.stop();
    micStream = null;
  }

  const currentCtx = audioCtx;
  audioCtx = null;

  activeInputMode = null;
  micMuted = false;
  micLevelFill.style.width = "0%";
  muteBtn.classList.remove("muted");
  muteBtn.textContent = "Mute";
  muteBtn.setAttribute("aria-pressed", "false");
  syncCameraBadge();
  if (cameraHintText) {
    cameraHint.textContent = cameraHintText;
  } else {
    syncCameraHint();
  }
  setState(nextState, detail);
  if (preserveBanner) {
    showBanner(preserveBanner, nextState === "error" ? "error" : "warning");
  } else if (nextState !== "error") {
    clearBanner();
  }

  if (currentVad) {
    await currentVad.close();
  }
  if (currentCtx) {
    try { await currentCtx.close(); } catch { /* ignore */ }
  }
}

function toggleCall() {
  if (callActive || appState === "connecting") {
    void stopCall({ nextState: "idle", detail: "Call ended" });
  } else {
    void startCall();
  }
}

callBtn.addEventListener("click", toggleCall);
callActionBtn.addEventListener("click", toggleCall);
interruptBtn.addEventListener("click", () => interruptPlayback());

muteBtn.addEventListener("click", () => {
  if (!callActive || !micStream) return;
  micMuted = !micMuted;
  for (const track of micStream.getAudioTracks()) track.enabled = !micMuted;
  if (micMuted) localVad?.candidate.reset();
  muteBtn.classList.toggle("muted", micMuted);
  muteBtn.textContent = micMuted ? "Unmute" : "Mute";
  muteBtn.setAttribute("aria-pressed", String(micMuted));
});

localVadToggle.addEventListener("change", () => {
  if (!localVadToggle.checked) {
    localVad?.candidate.reset();
    handleLocalSpeech(false);
    vadStatus.textContent = "Local VAD disabled — auto barge-in and local latency disabled; use Interrupt button";
  } else if (callActive) {
    vadStatus.textContent = localVad?.instance
      ? "Local Silero VAD active"
      : localVad
        ? "Local VAD unavailable — auto barge-in and local latency disabled; use Interrupt button"
        : "Local VAD will activate on next call; use Interrupt button for now";
  } else {
    vadStatus.textContent = "Local speech-end detection & barge-in ducking";
  }
});

window.addEventListener("pagehide", () => {
  if (callActive) void stopCall();
  disableCameraStream();
});

void loadConfig();
void watchCameraPermission();
