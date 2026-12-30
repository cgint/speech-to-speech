import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "node:http";
import { existsSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { chromium } from "@playwright/test";

async function launchChromium(options = {}) {
  try {
    return await chromium.launch({ headless: true, ...options });
  } catch (err) {
    if (!String(err?.message || err).includes("Executable doesn't exist")) throw err;
    const cacheDir = process.env.PLAYWRIGHT_BROWSERS_PATH || path.join(os.homedir(), ".cache", "ms-playwright");
    const entries = await readdir(cacheDir).catch(() => []);
    for (const prefix of ["chromium-", "chromium_headless_shell-"]) {
      const match = entries.filter((name) => name.startsWith(prefix)).sort().reverse()[0];
      if (!match) continue;
      const exe = prefix === "chromium-"
        ? path.join(cacheDir, match, "chrome-linux64", "chrome")
        : path.join(cacheDir, match, "chrome-headless-shell-linux64", "chrome-headless-shell");
      if (existsSync(exe)) {
        return chromium.launch({ headless: true, ...options, executablePath: exe });
      }
    }
    throw err;
  }
}

import { PlaybackLatency } from "../static/latency.js";
import { TOOL_DEFS, ToolExecutor, execWebSearch, extractToolCall, getActiveToolDefs } from "../static/tools.js";

const omniRoot = path.resolve(import.meta.dirname, "..");
const staticRoot = path.join(omniRoot, "static");
const repoRoot = path.resolve(omniRoot, "..");
const vadAssets = new Set(["bundle.min.js", "vad.worklet.bundle.min.js", "silero_vad_v6.onnx"]);

// ── 1. PlaybackLatency unit tests ─────────────────────────────────────────

test("PlaybackLatency measures speech-end to first audible playback on one clock and resets", () => {
  let now = 1000;
  const lat = new PlaybackLatency({ now: () => now });

  assert.equal(lat.audible(), null);

  lat.speechEnded("local");
  assert.equal(lat.audible(), null, "audible before responseStarted must return null");

  now = 1045;
  lat.responseStarted("resp-1");
  now = 1185.5;
  assert.deepEqual(lat.audible(), {
    elapsedMs: 185.5,
    source: "local",
    responseId: "resp-1",
  });
  assert.equal(lat.audible(), null, "audible must fire at most once per turn");

  lat.speechEnded("server");
  now = 1260;
  lat.responseStarted("resp-2");
  now = 1500;
  assert.deepEqual(lat.audible(), {
    elapsedMs: 314.5,
    source: "server",
    responseId: "resp-2",
  });

  lat.speechEnded("local");
  lat.responseStarted("resp-3");
  lat.reset();
  assert.equal(lat.audible(), null);
});

// ── 2. Tool catalog & call_id deduplication tests ─────────────────────────

test("Tool catalog advertises web_search only when enabled and never declares camera_snapshot", () => {
  assert.equal(Object.hasOwn(TOOL_DEFS, "camera_snapshot"), false);

  const withoutSearch = getActiveToolDefs({ searchEnabled: false, webSearchEnabled: true });
  assert.deepEqual(
    withoutSearch.map((t) => t.name),
    ["canvas_add_card", "canvas_update_card", "canvas_remove_card"],
  );

  const userDisabledSearch = getActiveToolDefs({ searchEnabled: true, webSearchEnabled: false });
  assert.deepEqual(
    userDisabledSearch.map((t) => t.name),
    ["canvas_add_card", "canvas_update_card", "canvas_remove_card"],
  );

  const withSearch = getActiveToolDefs({ searchEnabled: true, webSearchEnabled: true });
  assert.deepEqual(
    withSearch.map((t) => t.name),
    ["web_search", "canvas_add_card", "canvas_update_card", "canvas_remove_card"],
  );
  assert.equal(withSearch.some((t) => t.name === "camera_snapshot"), false);
});

test("extractToolCall supports both response.output_item.done and response.function_call_arguments.done", () => {
  assert.deepEqual(
    extractToolCall({
      type: "response.function_call_arguments.done",
      call_id: "call_1",
      name: "canvas_add_card",
      arguments: '{"kind":"fact","title":"Pi"}',
    }),
    { callId: "call_1", name: "canvas_add_card", arguments: '{"kind":"fact","title":"Pi"}' },
  );
  assert.deepEqual(
    extractToolCall({
      type: "response.output_item.done",
      item: {
        type: "function_call",
        call_id: "call_1",
        name: "canvas_add_card",
        arguments: '{"kind":"fact","title":"Pi"}',
      },
    }),
    { callId: "call_1", name: "canvas_add_card", arguments: '{"kind":"fact","title":"Pi"}' },
  );
  assert.equal(
    extractToolCall({ type: "response.output_item.done", item: { type: "message", role: "assistant" } }),
    null,
  );
});

test("ToolExecutor deduplicates by call_id across both server event shapes and concurrent dispatches", async () => {
  const calls = [];
  const fakeCanvas = {
    addCard: (args, callId) => { calls.push(["add", args, callId]); return { card_id: "c1", added: true }; },
    updateCard: (args, callId) => { calls.push(["update", args, callId]); return { card_id: args.card_id, updated: true }; },
    removeCard: (args, callId) => { calls.push(["remove", args, callId]); return { card_id: args.card_id, removed: true }; },
  };
  let searchCount = 0;
  const executor = new ToolExecutor({
    canvas: fakeCanvas,
    isSearchEnabled: () => true,
    searchFn: async (query) => {
      searchCount += 1;
      await new Promise((r) => setTimeout(r, 15));
      return JSON.stringify({ query, results: [{ title: "Hit", snippet: "S", url: "https://example.com" }] });
    },
  });

  // Order 1: function_call_arguments.done then output_item.done
  const first = await executor.handleServerEvent({
    type: "response.function_call_arguments.done",
    call_id: "call_add",
    name: "canvas_add_card",
    arguments: JSON.stringify({ kind: "decision", title: "Use WebSocket" }),
  });
  const dup = await executor.handleServerEvent({
    type: "response.output_item.done",
    item: {
      type: "function_call",
      call_id: "call_add",
      name: "canvas_add_card",
      arguments: JSON.stringify({ kind: "decision", title: "Use WebSocket" }),
    },
  });
  assert.equal(first.duplicate, false);
  assert.equal(dup.duplicate, true);
  assert.equal(calls.length, 1);

  // Order 2: concurrent output_item.done then function_call_arguments.done for async web_search
  const [s1, s2] = await Promise.all([
    executor.handleServerEvent({
      type: "response.output_item.done",
      item: { type: "function_call", call_id: "call_search", name: "web_search", arguments: '{"query":"minicpm-o"}' },
    }),
    executor.handleServerEvent({
      type: "response.function_call_arguments.done",
      call_id: "call_search",
      name: "web_search",
      arguments: '{"query":"minicpm-o"}',
    }),
  ]);
  assert.equal(searchCount, 1);
  assert.equal(s1.duplicate, false);
  assert.equal(s2.duplicate, true);
  assert.match(s1.output, /minicpm-o/);

  executor.reset();
  const afterReset = await executor.handleServerEvent({
    type: "response.function_call_arguments.done",
    call_id: "call_add",
    name: "canvas_add_card",
    arguments: JSON.stringify({ kind: "note", title: "After reset" }),
  });
  assert.equal(afterReset.duplicate, false);
  assert.equal(calls.length, 2);
});

test("execWebSearch posts to /search and formats results", async () => {
  const seen = [];
  const output = await execWebSearch("weather zurich", {
    fetchImpl: async (url, opts) => {
      seen.push({ url, opts });
      return {
        ok: true,
        json: async () => ({
          answer: "18C Sunny",
          results: [{ title: "Meteo", snippet: "Clear sky", url: "https://meteo.example" }],
        }),
      };
    },
  });
  assert.equal(seen[0].url, "/search");
  assert.equal(seen[0].opts.method, "POST");
  assert.deepEqual(JSON.parse(seen[0].opts.body), { query: "weather zurich" });
  const parsed = JSON.parse(output);
  assert.equal(parsed.answer, "18C Sunny");
  assert.equal(parsed.results[0].title, "Meteo");
});

// ── 3. Browser DOM tests: Canvas CRUD + Mermaid/SVG sanitization ──────────

test("CanvasView supports all 5 card kinds, CRUD, Mermaid rendering, and strict SVG sanitization", async (t) => {
  const browser = await launchChromium();
  t.after(() => browser.close());
  const page = await browser.newPage();

  await page.route("http://omni-canvas.test/**", async (route) => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname === "/") {
      await route.fulfill({ contentType: "text/html", body: '<!doctype html><div id="canvas"></div>' });
    } else if (pathname === "/canvas.js") {
      await route.fulfill({
        contentType: "text/javascript",
        body: await readFile(path.join(staticRoot, "canvas.js"), "utf8"),
      });
    } else {
      await route.abort();
    }
  });

  await page.goto("http://omni-canvas.test/");
  const summary = await page.evaluate(async () => {
    const { CanvasView, sanitizeSvg } = await import("/canvas.js");
    const root = document.querySelector("#canvas");
    const canvas = new CanvasView(root);

    const rFact = canvas.addCard({ card_id: "c1", kind: "fact", title: "Fact 1", body: "<img src=x onerror=alert(1)>", tags: ["v1"] }, "call1");
    const rDup = canvas.addCard({ kind: "fact", title: "Dup" }, "call1");
    const rDec = canvas.addCard({ card_id: "c2", kind: "decision", title: "Ship Omni" }, "call2");
    const rAct = canvas.addCard({ card_id: "c3", kind: "action_item", title: "Write tests", status: "Open" }, "call3");
    const rNote = canvas.addCard({ card_id: "c4", kind: "note", title: "Note 1" }, "call4");
    const rFlow = canvas.addCard({
      card_id: "c5",
      kind: "diagram",
      title: "Flow",
      diagram_type: "mermaid",
      diagram_code: "```mermaid\nflowchart LR\nA[Audio] -->|1fps| B{Omni} -.-> C([Reply])\n```",
    }, "call5");
    const rSeq = canvas.addCard({
      card_id: "c6",
      kind: "diagram",
      title: "Seq",
      diagram_code: "sequenceDiagram\nUser->>Omni: Speak\nOmni-->>User: Audio",
    }, "call6");
    const rSvg = canvas.addCard({
      card_id: "c7",
      kind: "diagram",
      title: "Unsafe SVG",
      diagram_type: "svg",
      diagram_code:
        '<svg viewBox="0 0 40 40" onload="alert(1)"><script>alert(1)</script><foreignObject><div>bad</div></foreignObject><a href="javascript:alert(1)"><rect width="12" height="12"/></a><rect width="10" height="10" fill="url(javascript:alert(1))" onclick="alert(1)"/></svg>',
    }, "call7");
    const rUnsupported = canvas.addCard({
      card_id: "c8",
      kind: "diagram",
      title: "Unsupported pie",
      diagram_code: 'pie\n "A": 1',
    }, "call8");

    const upd = canvas.updateCard({ card_id: "c3", status: "Done", title: "Tests written" }, "call_u1");
    const updDup = canvas.updateCard({ card_id: "c3", title: "Should not apply" }, "call_u1");

    const docTypeRejected = sanitizeSvg("<!DOCTYPE svg><svg></svg>") === null;
    const totalBeforeRemove = document.querySelectorAll(".canvas-card").length;
    const rem = canvas.removeCard({ card_id: "c4" }, "call_r1");
    const totalAfterRemove = document.querySelectorAll(".canvas-card").length;

    return {
      rFact, rDup, rDec, rAct, rNote, rFlow, rSeq, rSvg, rUnsupported,
      upd, updDup, docTypeRejected, totalBeforeRemove, rem, totalAfterRemove,
      unsafeElements: document.querySelectorAll(".canvas-card svg script, .canvas-card svg foreignObject, .canvas-card svg a, .canvas-card svg [onclick], .canvas-card svg [onload], .canvas-card svg [fill^='url']").length,
      svgCount: document.querySelectorAll(".canvas-card svg").length,
      safeRectCount: document.querySelectorAll(".canvas-card svg rect[width='10']").length,
      imgCount: document.querySelectorAll(".canvas-card img").length,
      updatedTitle: document.querySelector('[data-card-id="c3"] .canvas-title')?.textContent,
      updatedStatus: document.querySelector('[data-card-id="c3"] .canvas-status')?.textContent,
      pieText: document.querySelector('[data-card-id="c8"] pre')?.textContent,
    };
  });

  assert.equal(summary.rFact.added, true);
  assert.equal(summary.rDup.added, true);
  assert.equal(summary.upd.updated, true);
  assert.equal(summary.updDup.updated, true);
  assert.equal(summary.rem.removed, true);
  assert.equal(summary.docTypeRejected, true);
  assert.equal(summary.totalBeforeRemove, 8);
  assert.equal(summary.totalAfterRemove, 7);
  assert.equal(summary.unsafeElements, 0);
  assert.equal(summary.svgCount, 3);
  assert.equal(summary.safeRectCount, 1);
  assert.equal(summary.imgCount, 0);
  assert.equal(summary.updatedTitle, "Tests written");
  assert.equal(summary.updatedStatus, "Done");
  assert.match(summary.pieText, /pie/);
});

// ── 4. End-to-end browser UI + WebSocket + Camera + Audio test ────────────

function createStaticServer({ searchEnabled = true } = {}) {
  return createServer(async (req, res) => {
    const pathname = new URL(req.url, "http://127.0.0.1").pathname;
    if (pathname === "/config") {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({
        omniBackendConfigured: true,
        searchEnabled,
        defaultInputMode: "audio",
      }));
      return;
    }
    if (pathname === "/search" && req.method === "POST") {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({
        query: body.query,
        answer: "Mock search answer",
        results: [{ title: "Result 1", snippet: "Snippet 1", url: "https://example.com/1" }],
      }));
      return;
    }
    if (pathname.startsWith("/vendor/local-vad/")) {
      const asset = path.basename(pathname);
      const pkg = vadAssets.has(asset) ? "@ricky0123/vad-web" : "onnxruntime-web";
      const file = path.join(omniRoot, "node_modules", pkg, "dist", asset);
      try {
        const mime = file.endsWith(".wasm") ? "application/wasm"
          : /\.m?js$/.test(file) ? "text/javascript" : "application/octet-stream";
        res.setHeader("Content-Type", mime);
        res.end(await readFile(file));
      } catch {
        res.writeHead(404).end();
      }
      return;
    }
    const rel = pathname === "/" ? "/index.html" : pathname.replace(/^\/static/, "");
    const file = path.resolve(staticRoot, `.${rel}`);
    if (!file.startsWith(staticRoot + path.sep)) {
      res.writeHead(403).end();
      return;
    }
    try {
      const content = await readFile(file);
      const mime = file.endsWith(".html") ? "text/html"
        : file.endsWith(".css") ? "text/css"
          : /\.m?js$/.test(file) ? "text/javascript" : "application/octet-stream";
      res.setHeader("Content-Type", mime);
      res.end(content);
    } catch {
      res.writeHead(404).end();
    }
  });
}

test("Standalone Omni UI integrates /config, /ws, call_id dedup, metrics, playback latency, and Live 1fps Video teardown", { timeout: 30_000 }, async (t) => {
  const server = createStaticServer({ searchEnabled: false });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const wavBuf = await readFile(path.join(repoRoot, "src/speech_to_speech/TTS/ref_audio.wav"));
  const wavBase64 = wavBuf.toString("base64");

  const browser = await launchChromium({
    args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      "--autoplay-policy=no-user-gesture-required",
    ],
  });
  t.after(() => browser.close());
  const page = await browser.newPage();

  const notFoundUrls = [];
  page.on("response", (res) => {
    if (res.status() === 404) notFoundUrls.push(res.url());
  });

  // Mock WebSocket + controllable mic stream (returning clones) so real LocalVad triggers without fabricated server VAD events.
  await page.addInitScript((b64) => {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    const wavArrayBuffer = bytes.buffer;

    let micCtx = null;
    let micDest = null;
    let speechBuffer = null;
    const origGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (constraints && constraints.audio && !constraints.video) {
        if (!micCtx) {
          micCtx = new AudioContext();
          micDest = micCtx.createMediaStreamDestination();
          const osc = micCtx.createOscillator();
          const zero = micCtx.createGain();
          zero.gain.value = 0;
          osc.connect(zero).connect(micDest);
          osc.start();
          speechBuffer = await micCtx.decodeAudioData(wavArrayBuffer.slice(0));
        }
        if (micCtx.state === "suspended") await micCtx.resume();
        return micDest.stream.clone();
      }
      return origGetUserMedia(constraints);
    };
    window.__injectSpeech = (sec = 1.5) => {
      const src = micCtx.createBufferSource();
      src.buffer = speechBuffer;
      src.connect(micDest);
      src.start(0, 0, Math.min(sec, speechBuffer.duration));
    };

    window.__wsSent = [];
    window.__wsInstances = [];
    class FakeWebSocket extends EventTarget {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSING = 2;
      static CLOSED = 3;
      constructor(url) {
        super();
        this.url = url;
        this.readyState = FakeWebSocket.CONNECTING;
        window.__wsInstances.push(this);
        queueMicrotask(() => {
          this.readyState = FakeWebSocket.OPEN;
          this.dispatchEvent(new Event("open"));
          this._emitServer({ type: "session.created", session: { id: "sess_1" } });
        });
      }
      send(data) {
        window.__wsSent.push(JSON.parse(data));
      }
      close(code = 1000, reason = "") {
        this.readyState = FakeWebSocket.CLOSED;
        this.dispatchEvent(new CloseEvent("close", { code, reason }));
      }
      _emitServer(obj) {
        this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(obj) }));
      }
    }
    window.WebSocket = FakeWebSocket;
  }, wavBase64);

  await page.goto(baseUrl);
  assert.equal(await page.title(), "MiniCPM-o 5.5 — Standalone Omni");
  assert.equal(notFoundUrls.length, 0, `unexpected 404s: ${notFoundUrls.join(", ")}`);

  // Search toggle disabled when /config searchEnabled: false
  await page.waitForFunction(() => document.querySelector("#web-search-toggle").disabled === true);

  // Turn Camera ON ("Live 1fps Video") and start call
  await page.locator("#camera-toggle").check();
  await page.waitForFunction(() => document.querySelector("#cam-preview").hidden === false);
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__omniDemo.getState().callActive === true);

  // Verify UI remains in "Connecting…" and does NOT send video frames until session.updated arrives
  const preReady = await page.evaluate(() => ({
    state: window.__omniDemo.getState(),
    badge: document.querySelector("#status-badge")?.textContent,
    videoFrames: window.__wsSent.filter((m) => m.type === "omni.video.frame").length,
  }));
  assert.equal(preReady.state.appState, "connecting");
  assert.equal(preReady.state.sessionReady, false);
  assert.equal(preReady.badge, "Connecting…");
  assert.equal(preReady.videoFrames, 0);

  // Emit session.updated -> UI transitions to Listening and 1fps video frames begin
  await page.evaluate(() => {
    window.__wsInstances[0]._emitServer({ type: "session.updated", session: { omni_input_mode: "omni" } });
  });
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "listening");
  await page.waitForFunction(() => window.__wsSent.some((m) => m.type === "omni.video.frame"));
  await page.waitForFunction(() => document.querySelector("#vad-status")?.textContent === "Local Silero VAD active");

  const sentInitial = await page.evaluate(() => window.__wsSent);
  const sessionUpdate = sentInitial.find((m) => m.type === "session.update");
  assert.equal(sessionUpdate.session.omni_input_mode, "omni");
  assert.deepEqual(
    sessionUpdate.session.tools.map((tool) => tool.name),
    ["canvas_add_card", "canvas_update_card", "canvas_remove_card"],
  );

  // Inject real speech into mic stream so Local Silero VAD detects speech start then speech end
  await page.evaluate(() => window.__injectSpeech(1.4));
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "user-speaking");
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "listening");

  // Drive server -> client events: duplicate tool call + unit metrics + audio delta + transcript
  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "response.created", response: { id: "resp_1" } });

    // Send BOTH function_call_arguments.done and output_item.done with the SAME call_id
    const args = JSON.stringify({ kind: "action_item", title: "Verify Omni audio" });
    ws._emitServer({
      type: "response.function_call_arguments.done",
      call_id: "call_dedup_1",
      name: "canvas_add_card",
      arguments: args,
    });
    ws._emitServer({
      type: "response.output_item.done",
      item: { type: "function_call", call_id: "call_dedup_1", name: "canvas_add_card", arguments: args },
    });

    ws._emitServer({
      type: "response.unit.metrics",
      unit_index: 1,
      wall_clock_ms: 142.5,
      ttfa_ms: 95.2,
    });
    ws._emitServer({
      type: "response.output_audio_transcript.delta",
      response_id: "resp_1",
      delta: "I see you on camera.",
    });

    // Generate 100ms of 24kHz PCM16 sine wave so AnalyserNode sees non-silent playback
    const samples = new Int16Array(2400);
    for (let i = 0; i < samples.length; i += 1) {
      samples[i] = Math.round(Math.sin((2 * Math.PI * 440 * i) / 24000) * 16000);
    }
    const bytes = new Uint8Array(samples.buffer);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 1) bin += String.fromCharCode(bytes[i]);
    ws._emitServer({
      type: "response.output_audio.delta",
      response_id: "resp_1",
      item_id: "item_1",
      delta: btoa(bin),
    });
    ws._emitServer({ type: "response.done", response: { id: "resp_1", status: "completed" } });
  });

  // Verify Canvas got exactly 1 card, tool output sent ONCE, transcript & metrics & local latency updated
  await page.waitForFunction(() => document.querySelectorAll(".canvas-card").length === 1);
  await page.waitForFunction(() => window.__omniDemo.getState().lastLatencyMs !== null);

  const afterEvents = await page.evaluate(() => ({
    toolOutputs: window.__wsSent.filter((m) => m.type === "conversation.item.create"),
    metricsText: document.querySelector("#metrics-readout").textContent,
    latencyText: document.querySelector("#latency-readout").textContent,
    transcriptText: document.querySelector("#transcript-list").textContent,
    latencyState: window.__omniDemo.getState().lastLatencyMs,
    latencySource: window.__omniDemo.getState().lastLatencySource,
  }));

  assert.equal(afterEvents.toolOutputs.length, 1);
  assert.equal(afterEvents.toolOutputs[0].item.call_id, "call_dedup_1");
  assert.match(afterEvents.metricsText, /wall_clock_ms=142\.5/);
  assert.match(afterEvents.latencyText, /ms \(local\)/);
  assert.equal(afterEvents.latencySource, "local");
  assert.ok(afterEvents.latencyState >= 0);
  assert.match(afterEvents.transcriptText, /I see you on camera\./);

  // Turning Camera OFF mid-call immediately stops frame transmission and ends the video call cleanly
  await page.locator("#camera-toggle").uncheck();
  await page.waitForFunction(() => window.__omniDemo.getState().callActive === false);
  const framesAtStop = await page.evaluate(() => window.__wsSent.filter((m) => m.type === "omni.video.frame").length);
  await new Promise((r) => setTimeout(r, 1200));
  const framesAfterOff = await page.evaluate(() => window.__wsSent.filter((m) => m.type === "omni.video.frame").length);
  assert.equal(framesAfterOff, framesAtStop, "no omni.video.frame may be sent after Camera OFF");
});

test("Local VAD barge-in and manual Interrupt both suppress in-flight cancelled response deltas", { timeout: 30_000 }, async (t) => {
  const server = createStaticServer({ searchEnabled: false });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  const wavBuf = await readFile(path.join(repoRoot, "src/speech_to_speech/TTS/ref_audio.wav"));
  const wavBase64 = wavBuf.toString("base64");

  const browser = await launchChromium({ args: ["--autoplay-policy=no-user-gesture-required"] });
  t.after(() => browser.close());
  const page = await browser.newPage();

  await page.addInitScript((b64) => {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    const wavArrayBuffer = bytes.buffer;
    let micCtx = null;
    let micDest = null;
    let speechBuffer = null;

    navigator.mediaDevices.getUserMedia = async () => {
      if (!micCtx) {
        micCtx = new AudioContext();
        micDest = micCtx.createMediaStreamDestination();
        const osc = micCtx.createOscillator();
        const zero = micCtx.createGain();
        zero.gain.value = 0;
        osc.connect(zero).connect(micDest);
        osc.start();
        speechBuffer = await micCtx.decodeAudioData(wavArrayBuffer.slice(0));
      }
      if (micCtx.state === "suspended") await micCtx.resume();
      return micDest.stream.clone();
    };
    window.__injectSpeech = (sec = 1.4) => {
      const src = micCtx.createBufferSource();
      src.buffer = speechBuffer;
      src.connect(micDest);
      src.start(0, 0, Math.min(sec, speechBuffer.duration));
    };

    const samples = new Int16Array(48000);
    for (let i = 0; i < samples.length; i += 1) {
      samples[i] = Math.round(Math.sin((2 * Math.PI * 440 * i) / 24000) * 16000);
    }
    const pcmBytes = new Uint8Array(samples.buffer);
    let bin = "";
    for (let i = 0; i < pcmBytes.length; i += 1) bin += String.fromCharCode(pcmBytes[i]);
    window.__pcmBase64 = btoa(bin);

    window.__wsSent = [];
    window.__wsInstances = [];
    class FakeWebSocket extends EventTarget {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSING = 2;
      static CLOSED = 3;
      constructor(url) {
        super();
        this.url = url;
        this.readyState = FakeWebSocket.CONNECTING;
        window.__wsInstances.push(this);
        queueMicrotask(() => {
          this.readyState = FakeWebSocket.OPEN;
          this.dispatchEvent(new Event("open"));
          this._emitServer({ type: "session.created", session: { id: "sess_int" } });
        });
      }
      send(data) {
        const parsed = JSON.parse(data);
        window.__wsSent.push(parsed);
        if (parsed.type === "session.update") {
          queueMicrotask(() => this._emitServer({ type: "session.updated", session: { omni_input_mode: "audio" } }));
        }
      }
      close(code = 1000, reason = "") {
        this.readyState = FakeWebSocket.CLOSED;
        this.dispatchEvent(new CloseEvent("close", { code, reason }));
      }
      _emitServer(obj) { this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(obj) })); }
    }
    window.WebSocket = FakeWebSocket;
  }, wavBase64);

  await page.goto(baseUrl);
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "listening");
  await page.waitForFunction(() => document.querySelector("#vad-status")?.textContent === "Local Silero VAD active");

  // 1. Manual Interrupt path
  assert.equal(await page.locator("#interrupt-btn").isDisabled(), true);
  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "response.created", response: { id: "resp_manual" } });
    ws._emitServer({ type: "response.output_audio_transcript.delta", response_id: "resp_manual", delta: "First part. " });
    ws._emitServer({ type: "response.output_audio.delta", response_id: "resp_manual", item_id: "i1", delta: window.__pcmBase64 });
  });
  await page.waitForFunction(() => document.querySelector("#interrupt-btn").disabled === false);
  await page.locator("#interrupt-btn").click();
  await page.waitForFunction(() => window.__omniDemo.getState().aiSpeaking === false);

  // Subsequent in-flight audio & transcript deltas for resp_manual MUST be suppressed
  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "response.output_audio.delta", response_id: "resp_manual", item_id: "i1", delta: window.__pcmBase64 });
    ws._emitServer({ type: "response.output_audio_transcript.delta", response_id: "resp_manual", delta: "STALE_DELTA_MANUAL" });
    ws._emitServer({ type: "response.output_audio_transcript.done", response_id: "resp_manual", transcript: "STALE_DONE_MANUAL" });
  });

  const afterManual = await page.evaluate(() => ({
    state: window.__omniDemo.getState(),
    interruptDisabled: document.querySelector("#interrupt-btn").disabled,
    transcript: document.querySelector("#transcript-list").textContent,
    clears: window.__wsSent.filter((m) => m.type === "output_audio_buffer.clear").length,
    cancels: window.__wsSent.filter((m) => m.type === "response.cancel").length,
  }));
  assert.equal(afterManual.state.aiSpeaking, false);
  assert.equal(afterManual.interruptDisabled, true);
  assert.ok(afterManual.state.cancelledResponseIds.includes("resp_manual"));
  assert.equal(afterManual.clears, 1);
  assert.equal(afterManual.cancels, 0, "must never send response.cancel upstream");
  assert.doesNotMatch(afterManual.transcript, /STALE_DELTA_MANUAL/);
  assert.doesNotMatch(afterManual.transcript, /STALE_DONE_MANUAL/);

  // response.done clears cancelled ID
  await page.evaluate(() => {
    window.__wsInstances[0]._emitServer({ type: "response.done", response: { id: "resp_manual", status: "cancelled" } });
  });
  await page.waitForFunction(() => !window.__omniDemo.getState().cancelledResponseIds.includes("resp_manual"));

  // 2. Local VAD barge-in path
  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "response.created", response: { id: "resp_vad" } });
    ws._emitServer({ type: "response.output_audio_transcript.delta", response_id: "resp_vad", delta: "Speaking now. " });
    ws._emitServer({ type: "response.output_audio.delta", response_id: "resp_vad", item_id: "i2", delta: window.__pcmBase64 });
  });
  await page.waitForFunction(() => window.__omniDemo.getState().aiSpeaking === true);

  await page.evaluate(() => window.__injectSpeech(1.2));
  await page.waitForFunction(() => window.__omniDemo.getState().cancelledResponseIds.includes("resp_vad"));

  // Subsequent in-flight audio & transcript deltas for resp_vad MUST be suppressed
  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "response.output_audio.delta", response_id: "resp_vad", item_id: "i2", delta: window.__pcmBase64 });
    ws._emitServer({ type: "response.output_audio_transcript.delta", response_id: "resp_vad", delta: "STALE_DELTA_VAD" });
    ws._emitServer({ type: "response.done", response: { id: "resp_vad", status: "cancelled" } });
  });

  const afterVad = await page.evaluate(() => ({
    state: window.__omniDemo.getState(),
    transcript: document.querySelector("#transcript-list").textContent,
    clears: window.__wsSent.filter((m) => m.type === "output_audio_buffer.clear").length,
    cancels: window.__wsSent.filter((m) => m.type === "response.cancel").length,
  }));
  assert.equal(afterVad.state.aiSpeaking, false);
  assert.equal(afterVad.clears, 2);
  assert.equal(afterVad.cancels, 0, "must never send response.cancel upstream");
  assert.doesNotMatch(afterVad.transcript, /STALE_DELTA_VAD/);
  assert.equal(afterVad.state.cancelledResponseIds.length, 0);
});

test("Honest Local VAD fallback, generation isolation on rapid stop/restart, fatal 1011 error retention, and camera degradation", { timeout: 30_000 }, async (t) => {
  const server = createStaticServer({ searchEnabled: false });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;

  const browser = await launchChromium({
    args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      "--autoplay-policy=no-user-gesture-required",
    ],
  });
  t.after(() => browser.close());
  const page = await browser.newPage();

  // Fail local VAD assets to verify honest degraded fallback UI (never "Server VAD active").
  await page.route("**/vendor/local-vad/**", (route) => route.abort());

  await page.addInitScript(() => {
    window.__wsInstances = [];
    class FakeWebSocket extends EventTarget {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSING = 2;
      static CLOSED = 3;
      constructor(url) {
        super();
        this.url = url;
        this.readyState = FakeWebSocket.CONNECTING;
        window.__wsInstances.push(this);
        queueMicrotask(() => {
          this.readyState = FakeWebSocket.OPEN;
          this.dispatchEvent(new Event("open"));
          this._emitServer({ type: "session.created", session: { id: `sess_${window.__wsInstances.length}` } });
        });
      }
      send() {}
      close(code = 1000, reason = "") {
        this.readyState = FakeWebSocket.CLOSED;
        this.dispatchEvent(new CloseEvent("close", { code, reason }));
      }
      _emitServer(obj) { this.dispatchEvent(new MessageEvent("message", { data: JSON.stringify(obj) })); }
    }
    window.WebSocket = FakeWebSocket;
  });

  await page.goto(baseUrl);

  // 1. Connecting… until session.updated, then fatal backend close (1011) retains error banner
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 1 && window.__wsInstances[0].readyState === 1);
  assert.equal(await page.locator("#status-badge").textContent(), "Connecting…");

  await page.evaluate(() => {
    const ws = window.__wsInstances[0];
    ws._emitServer({ type: "error", error: { type: "server_error", message: "Omni backend unavailable (1011)" } });
    ws.close(1011, "");
  });
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "error");
  assert.equal(await page.locator("#config-banner").isVisible(), true);
  assert.match(await page.locator("#config-banner").textContent(), /Omni backend unavailable \(1011\)/);
  assert.match(await page.locator("#status-detail").textContent(), /Omni backend unavailable \(1011\)/);

  // 2. Rapid stop/restart generation isolation + honest VAD fallback
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 2);
  await page.evaluate(() => window.__wsInstances[1]._emitServer({ type: "session.updated", session: { omni_input_mode: "audio" } }));
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "listening");
  await page.waitForFunction(() => (document.querySelector("#vad-status")?.textContent || "").includes("Local VAD unavailable"));
  const vadFallbackText = await page.locator("#vad-status").textContent();
  assert.doesNotMatch(vadFallbackText, /server VAD/i);
  assert.match(vadFallbackText, /Interrupt button/);

  // Rapid stop & restart
  await page.locator("#call-action-btn").click();
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 3);
  await page.evaluate(() => window.__wsInstances[2]._emitServer({ type: "session.updated", session: { omni_input_mode: "audio" } }));
  await page.waitForFunction(() => window.__omniDemo.getState().appState === "listening");

  // Stale socket (instance 1) emitting close/error MUST NOT tear down call #3 (instance 2)
  await page.evaluate(() => {
    const stale = window.__wsInstances[1];
    stale.dispatchEvent(new MessageEvent("message", { data: JSON.stringify({ type: "error", error: { message: "Stale socket error" } }) }));
    stale.dispatchEvent(new CloseEvent("close", { code: 1011, reason: "Stale close" }));
  });
  await new Promise((r) => setTimeout(r, 100));
  const afterStale = await page.evaluate(() => window.__omniDemo.getState());
  assert.equal(afterStale.callActive, true);
  assert.equal(afterStale.appState, "listening");

  // Mid-call camera toggle during audio-only call sets "call in progress", and 1011 close resets it
  await page.locator("#camera-toggle").check();
  await page.waitForFunction(() => document.querySelector("#cam-preview").hidden === false);
  assert.match(await page.locator("#camera-hint").textContent(), /call in progress/i);
  await page.evaluate(() => {
    const ws = window.__wsInstances[2];
    ws._emitServer({ type: "error", error: { type: "server_error", message: "Session context window full" } });
    ws.close(1011, "");
  });
  await page.waitForFunction(() => window.__omniDemo.getState().callActive === false && window.__omniDemo.getState().appState === "error");
  assert.doesNotMatch(await page.locator("#camera-hint").textContent(), /call in progress/i);
  await page.locator("#camera-toggle").uncheck();
  await page.waitForFunction(() => document.querySelector("#cam-preview").hidden === true);

  // Cross-call tool_call_id collision regression: tc_000001 in Call 1 + tc_000001 in Retry Call 2
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 4);
  await page.evaluate(() => {
    const ws = window.__wsInstances[3];
    ws._emitServer({ type: "session.updated", session: { omni_input_mode: "audio" } });
    ws._emitServer({
      type: "response.function_call_arguments.done",
      call_id: "tc_000001",
      name: "canvas_add_card",
      arguments: JSON.stringify({ kind: "fact", title: "Call 1 fact" }),
    });
  });
  await page.waitForFunction(() => document.querySelectorAll(".canvas-card").length === 1);
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__omniDemo.getState().callActive === false);

  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 5);
  await page.evaluate(() => {
    const ws = window.__wsInstances[4];
    ws._emitServer({ type: "session.updated", session: { omni_input_mode: "audio" } });
    ws._emitServer({
      type: "response.function_call_arguments.done",
      call_id: "tc_000001",
      name: "canvas_add_card",
      arguments: JSON.stringify({
        kind: "diagram",
        title: "Call 2 diagram",
        diagram_type: "mermaid",
        diagram_code: "graph TD\n  A[User] --> B[Assistant]\n  B --> A\n  A --> C[Response]\n  C --> B",
      }),
    });
  });
  await page.waitForFunction(() => document.querySelectorAll(".canvas-card").length === 2);
  const retryCanvas = await page.evaluate(() => {
    const cards = [...document.querySelectorAll(".canvas-card")];
    const second = cards[1];
    return {
      cardCount: cards.length,
      secondId: second?.getAttribute("data-card-id"),
      hasSvg: Boolean(second?.querySelector("svg")),
    };
  });
  assert.equal(retryCanvas.cardCount, 2);
  assert.equal(retryCanvas.secondId, "card-2");
  assert.equal(retryCanvas.hasSvg, true);
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__omniDemo.getState().callActive === false);

  // 3. Camera mute & video_frame_stale visibility
  await page.locator("#camera-toggle").check();
  await page.waitForFunction(() => document.querySelector("#cam-preview").hidden === false);
  await page.locator("#call-action-btn").click();
  await page.waitForFunction(() => window.__wsInstances.length === 6);
  await page.evaluate(() => {
    const ws = window.__wsInstances[5];
    ws._emitServer({ type: "session.updated", session: { omni_input_mode: "omni" } });
    ws._emitServer({ type: "error", error: { type: "invalid_request_error", code: "video_frame_stale", message: "video_frame_stale: no fresh frame" } });
  });
  await page.waitForFunction(() => (document.querySelector("#camera-hint")?.textContent || "").includes("video_frame_stale"));
  assert.equal(await page.locator("#config-banner").isVisible(), true);

  await page.evaluate(() => {
    const video = document.querySelector("#cam-video");
    const track = video.srcObject.getVideoTracks()[0];
    track.dispatchEvent(new Event("mute"));
  });
  await page.waitForFunction(() => document.querySelector("#cam-badge")?.textContent === "Camera muted");
  assert.match(await page.locator("#camera-hint").textContent(), /muted or stalled/);

  await page.locator("#call-action-btn").click();
});

test("LocalVad works in Chromium with local Silero assets", { timeout: 30_000 }, async (t) => {
  const server = createStaticServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const baseUrl = `http://127.0.0.1:${server.address().port}`;

  const wavPath = path.join(repoRoot, "src/speech_to_speech/TTS/ref_audio.wav");
  const wavBuf = await readFile(wavPath);

  const browser = await launchChromium({ args: ["--autoplay-policy=no-user-gesture-required"] });
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route(`${baseUrl}/speech.wav`, (route) => route.fulfill({ contentType: "audio/wav", body: wavBuf }));
  await page.goto(baseUrl);

  const result = await page.evaluate(async () => {
    const { LocalVad } = await import("/ws/local-vad.js");
    const context = new AudioContext();
    await context.resume();
    const destination = context.createMediaStreamDestination();
    const source = context.createBufferSource();
    source.buffer = await context.decodeAudioData(await (await fetch("/speech.wav")).arrayBuffer());
    source.connect(destination);
    const changes = [];
    const vad = new LocalVad({
      audioContext: context,
      stream: destination.stream,
      isEnabled: () => true,
      onChange: (active) => changes.push(active),
    });
    await vad.start();
    const loaded = Boolean(vad.instance);
    source.start(0, 0, Math.min(3, source.buffer.duration));
    const deadline = performance.now() + 10_000;
    while (performance.now() < deadline && !(changes.includes(true) && changes.at(-1) === false)) {
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    await vad.close();
    destination.stream.getTracks().forEach((track) => track.stop());
    await context.close();
    return { loaded, changes };
  });

  assert.equal(result.loaded, true);
  assert.ok(result.changes.includes(true), "Silero LocalVad should detect speech");
  assert.equal(result.changes.at(-1), false, "Silero LocalVad should release on trailing silence");
});
