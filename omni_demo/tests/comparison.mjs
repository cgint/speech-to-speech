#!/usr/bin/env node
/**
 * Playwright comparison harness measuring speech-end -> first audible browser
 * playback on both the legacy Modular demo (`http://localhost:7860`) and the
 * standalone Omni demo (`http://localhost:7861`) using the exact same browser
 * `performance.now()` clock and RMS threshold (-50 dBFS).
 *
 * Usage:
 *   node tests/comparison.mjs [--demo-url http://localhost:7860] [--omni-url http://localhost:7861] [--turns 3] [--timeout-ms 25000]
 */

import { existsSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { chromium } from "@playwright/test";

const SPEAKING_OPEN_DB = -50;
const DRAIN_SILENCE_MS = 1000;
const VAD_READY_TIMEOUT_MS = 10_000;

async function launchChromium(options = {}) {
  try {
    return await chromium.launch(options);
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
        return chromium.launch({ ...options, executablePath: exe });
      }
    }
    throw err;
  }
}

function parseArgs(argv) {
  const opts = {
    demoUrl: process.env.DEMO_URL || "http://localhost:7860",
    omniUrl: process.env.OMNI_URL || "http://localhost:7861",
    wavPath: process.env.SPEECH_WAV || path.resolve(import.meta.dirname, "../../src/speech_to_speech/TTS/ref_audio.wav"),
    turns: Number(process.env.COMPARE_TURNS || 3),
    timeoutMs: Number(process.env.COMPARE_TIMEOUT_MS || 25_000),
    headless: process.env.HEADLESS !== "0",
    help: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--demo-url") opts.demoUrl = argv[++i];
    else if (arg === "--omni-url") opts.omniUrl = argv[++i];
    else if (arg === "--wav") opts.wavPath = argv[++i];
    else if (arg === "--turns") opts.turns = Number(argv[++i]);
    else if (arg === "--timeout-ms") opts.timeoutMs = Number(argv[++i]);
    else if (arg === "--headed") opts.headless = false;
  }
  return opts;
}

function summarize(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  return {
    count: sorted.length,
    minMs: Number(sorted[0].toFixed(1)),
    medianMs: Number(median.toFixed(1)),
    meanMs: Number((sum / sorted.length).toFixed(1)),
    maxMs: Number(sorted[sorted.length - 1].toFixed(1)),
  };
}

/**
 * Inject a deterministic MediaStream driver and unified output audio tap into
 * the browser page. Both Modular and Omni use the exact same `performance.now()`
 * clock, `-50 dBFS` RMS threshold, and `micDest.stream.clone()` mic source.
 */
async function installAudioHarness(page, wavBase64) {
  await page.addInitScript(({ b64, speakingOpenDb }) => {
    const raw = atob(b64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    const wavArrayBuffer = bytes.buffer;

    const rmsThreshold = Math.pow(10, speakingOpenDb / 20);

    let micCtx = null;
    let micDest = null;
    let speechBuffer = null;

    // Track LocalVad (`MicVAD.new`) lifecycle regardless of app DOM structure.
    const vadState = {
      sawLoader: false,
      ready: false,
      failed: false,
    };
    let vadRef;
    const wrapVadGlobal = (val) => {
      if (val && val.MicVAD && typeof val.MicVAD.new === "function" && !val.MicVAD.__wrappedByCompare) {
        const origNew = val.MicVAD.new.bind(val.MicVAD);
        val.MicVAD.new = async (...args) => {
          vadState.sawLoader = true;
          try {
            const inst = await origNew(...args);
            vadState.ready = true;
            return inst;
          } catch (err) {
            vadState.failed = true;
            throw err;
          }
        };
        val.MicVAD.__wrappedByCompare = true;
      }
      return val;
    };
    try {
      Object.defineProperty(globalThis, "vad", {
        configurable: true,
        enumerable: true,
        get() { return vadRef; },
        set(val) { vadRef = wrapVadGlobal(val); },
      });
    } catch {
      // Fallback if globalThis.vad is non-configurable.
    }

    // Intercept AudioNode connections to AudioDestinationNode so every playback
    // graph is tapped identically via an AnalyserNode without altering audio.
    const monitors = [];
    const ctxMonitors = new WeakMap();
    const origConnect = AudioNode.prototype.connect;
    const origDisconnect = AudioNode.prototype.disconnect;

    function getMonitorForDestination(dest) {
      const ctx = dest.context;
      let mon = ctxMonitors.get(ctx);
      if (!mon) {
        const tapGain = ctx.createGain();
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0;
        origConnect.call(tapGain, analyser);
        origConnect.call(tapGain, dest);
        mon = { ctx, dest, tapGain, analyser, buf: new Uint8Array(analyser.fftSize) };
        ctxMonitors.set(ctx, mon);
        monitors.push(mon);
      }
      return mon;
    }

    AudioNode.prototype.connect = function patchedConnect(target, ...rest) {
      if (
        target
        && typeof AudioDestinationNode !== "undefined"
        && target instanceof AudioDestinationNode
        && target.context !== micCtx
      ) {
        const mon = getMonitorForDestination(target);
        origConnect.call(this, mon.tapGain, ...rest);
        return target;
      }
      return origConnect.call(this, target, ...rest);
    };

    AudioNode.prototype.disconnect = function patchedDisconnect(...args) {
      if (
        args[0]
        && typeof AudioDestinationNode !== "undefined"
        && args[0] instanceof AudioDestinationNode
      ) {
        const mon = ctxMonitors.get(args[0].context);
        if (mon) return origDisconnect.call(this, mon.tapGain, ...args.slice(1));
      }
      return origDisconnect.call(this, ...args);
    };

    let turnSeq = 0;
    let activeTurn = null;
    let lastGlobalAudibleAt = 0;

    function sampleOutputRms() {
      let maxRms = 0;
      for (const mon of monitors) {
        if (mon.ctx.state === "closed") continue;
        mon.analyser.getByteTimeDomainData(mon.buf);
        let sum = 0;
        for (let i = 0; i < mon.buf.length; i += 1) {
          const sample = (mon.buf[i] - 128) / 128;
          sum += sample * sample;
        }
        const rms = Math.sqrt(sum / mon.buf.length);
        if (rms > maxRms) maxRms = rms;
      }
      return maxRms;
    }

    setInterval(() => {
      const now = performance.now();
      const rms = sampleOutputRms();
      if (rms > rmsThreshold) {
        lastGlobalAudibleAt = now;
        if (activeTurn && now >= activeTurn.speechStartedAt) {
          if (activeTurn.firstAudibleAt === null) {
            activeTurn.firstAudibleAt = now;
          }
          activeTurn.lastAudibleAt = now;
          if (rms > activeTurn.peakRms) activeTurn.peakRms = rms;
        }
      }
    }, 10);

    const origGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (constraints && constraints.audio && !constraints.video) {
        if (!micCtx) {
          micCtx = new AudioContext();
          micDest = micCtx.createMediaStreamDestination();
          // Keep stream alive with a zero-gain oscillator so tracks remain active during silence.
          const osc = micCtx.createOscillator();
          const zero = micCtx.createGain();
          zero.gain.value = 0;
          osc.connect(zero).connect(micDest);
          osc.start();
          speechBuffer = await micCtx.decodeAudioData(wavArrayBuffer.slice(0));
        }
        if (micCtx.state === "suspended") await micCtx.resume();
        // Always return a clone so permission-probe track.stop() never kills micDest.stream.
        return micDest.stream.clone();
      }
      return origGetUserMedia(constraints);
    };

    window.__compareHarness = {
      playSpeechTurn(maxSeconds = 2.2) {
        if (!micCtx || !micDest || !speechBuffer) {
          throw new Error("Mic stream not initialized yet");
        }
        const id = ++turnSeq;
        const src = micCtx.createBufferSource();
        src.buffer = speechBuffer;
        src.connect(micDest);
        const dur = Math.min(maxSeconds, speechBuffer.duration);
        const startedAt = performance.now();
        const turn = {
          id,
          speechStartedAt: startedAt,
          expectedEndAt: startedAt + dur * 1000,
          speechEndedAt: null,
          firstAudibleAt: null,
          lastAudibleAt: null,
          peakRms: 0,
        };
        activeTurn = turn;
        src.onended = () => {
          if (turn.speechEndedAt === null) {
            turn.speechEndedAt = performance.now();
          }
        };
        src.start(0, 0, dur);
        return { id, startedAt, durationMs: Number((dur * 1000).toFixed(1)) };
      },

      getTurnMeasurement(turnId) {
        if (!activeTurn || activeTurn.id !== turnId) return null;
        const now = performance.now();
        const speechEndedAt = activeTurn.speechEndedAt;
        const firstAudibleAt = activeTurn.firstAudibleAt;
        const lastAudibleAt = activeTurn.lastAudibleAt;
        return {
          id: activeTurn.id,
          speechStartedAt: activeTurn.speechStartedAt,
          speechEndedAt,
          firstAudibleAt,
          lastAudibleAt,
          peakRms: Number(activeTurn.peakRms.toFixed(4)),
          silenceAfterPlaybackMs: lastAudibleAt !== null ? now - lastAudibleAt : 0,
          elapsedMs: firstAudibleAt !== null && speechEndedAt !== null
            ? Number((firstAudibleAt - speechEndedAt).toFixed(1))
            : null,
        };
      },

      getReadiness() {
        return {
          vadState: { ...vadState },
          monitorCount: monitors.length,
          lastGlobalAudibleAt,
          now: performance.now(),
        };
      },
    };
  }, { b64: wavBase64, speakingOpenDb: SPEAKING_OPEN_DB });
}

async function checkReachable(url) {
  const res = await fetch(url, { signal: AbortSignal.timeout(4000) });
  if (!res.ok) throw new Error(`${url} returned HTTP ${res.status}`);
}

async function waitForOutputSilence(page, silenceMs, timeoutMs) {
  const startedWaitAt = await page.evaluate(() => performance.now());
  await page.waitForFunction(
    ({ since, quietMs }) => {
      const status = window.__compareHarness?.getReadiness();
      if (!status) return false;
      const refTime = Math.max(since, status.lastGlobalAudibleAt);
      return status.now - refTime >= quietMs;
    },
    { since: startedWaitAt, quietMs: silenceMs },
    { timeout: timeoutMs },
  );
}

async function runInstrumentedTurns(page, turns, timeoutMs) {
  const results = [];
  for (let i = 0; i < turns; i += 1) {
    // Ensure output channel is silent before injecting the next turn's speech.
    await waitForOutputSilence(page, 400, timeoutMs);

    const { id, durationMs } = await page.evaluate(() => window.__compareHarness.playSpeechTurn(2.2));

    // Wait for both speech end and first audible playback on the shared clock.
    const startHandle = await page.waitForFunction(
      (turnId) => {
        const m = window.__compareHarness?.getTurnMeasurement(turnId);
        return m && m.elapsedMs !== null ? m : null;
      },
      id,
      { timeout: timeoutMs },
    );
    const firstAudible = await startHandle.jsonValue();

    // Wait for playback drain (continuous silence window after last audible output).
    const drainHandle = await page.waitForFunction(
      ({ turnId, drainMs }) => {
        const m = window.__compareHarness?.getTurnMeasurement(turnId);
        return m && m.silenceAfterPlaybackMs >= drainMs ? m : null;
      },
      { turnId: id, drainMs: DRAIN_SILENCE_MS },
      { timeout: timeoutMs },
    );
    const drained = await drainHandle.jsonValue();

    results.push({
      turn: i + 1,
      elapsedMs: firstAudible.elapsedMs,
      speechDurationMs: durationMs,
      playbackSpanMs: Number((drained.lastAudibleAt - drained.firstAudibleAt).toFixed(1)),
      peakRms: drained.peakRms,
    });
  }
  return results;
}

async function measureDemo(browser, url, wavBase64, turns, timeoutMs) {
  const context = await browser.newContext({ permissions: ["microphone"] });
  const page = await context.newPage();
  await installAudioHarness(page, wavBase64);
  await page.goto(url, { waitUntil: "domcontentloaded" });

  // Wait for idle start button (#main-circle)
  const circle = page.locator("#main-circle");
  await circle.waitFor({ state: "visible", timeout: timeoutMs });
  await circle.click();

  // Wait until backend connection is live (.orb-wrap.live)
  await page.waitForFunction(
    () => document.querySelector(".orb-wrap")?.classList.contains("live"),
    null,
    { timeout: timeoutMs },
  );

  // Wait for Local VAD (if enabled) to finish loading, or bounded fallback if disabled/not used.
  const vadStartWait = Date.now();
  await page.waitForFunction(
    ({ startedMs, maxWaitMs }) => {
      const localVadSelect = document.querySelector("#local-vad");
      if (localVadSelect && localVadSelect.value === "false") return true;
      const r = window.__compareHarness?.getReadiness();
      if (!r) return false;
      if (r.vadState.ready || r.vadState.failed) return true;
      return Date.now() - startedMs > maxWaitMs;
    },
    { startedMs: vadStartWait, maxWaitMs: Math.min(timeoutMs, VAD_READY_TIMEOUT_MS) },
    { timeout: timeoutMs },
  );

  // Drain any startup greeting before Turn 1.
  await waitForOutputSilence(page, 600, timeoutMs);

  const results = await runInstrumentedTurns(page, turns, timeoutMs);

  await page.locator("#stop-btn").click().catch(() => {});
  await context.close();
  return results;
}

async function measureOmni(browser, url, wavBase64, turns, timeoutMs) {
  const context = await browser.newContext({ permissions: ["microphone"] });
  const page = await context.newPage();
  await installAudioHarness(page, wavBase64);
  await page.goto(url, { waitUntil: "domcontentloaded" });

  await page.locator("#call-action-btn").click();

  // Wait until backend confirms readiness via session.updated (appState === "listening")
  await page.waitForFunction(
    () => {
      const s = window.__omniDemo?.getState();
      return s?.callActive === true && s?.sessionReady === true && s?.appState === "listening";
    },
    null,
    { timeout: timeoutMs },
  );

  // Wait until Local Silero VAD has settled (active, unavailable, or disabled)
  await page.waitForFunction(
    () => {
      const txt = (document.querySelector("#vad-status")?.textContent || "").trim();
      return txt.length > 0 && !txt.startsWith("Starting local Silero VAD");
    },
    null,
    { timeout: Math.min(timeoutMs, VAD_READY_TIMEOUT_MS) },
  );

  await waitForOutputSilence(page, 600, timeoutMs);

  const results = await runInstrumentedTurns(page, turns, timeoutMs);

  await page.locator("#call-action-btn").click().catch(() => {});
  await context.close();
  return results;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      "Usage: node tests/comparison.mjs [--demo-url URL] [--omni-url URL] [--wav PATH] [--turns N] [--timeout-ms MS] [--headed]",
    );
    process.exit(0);
  }

  await checkReachable(opts.demoUrl);
  await checkReachable(opts.omniUrl);

  const wavBuf = await readFile(opts.wavPath);
  const wavBase64 = wavBuf.toString("base64");

  const browser = await launchChromium({
    headless: opts.headless,
    args: ["--autoplay-policy=no-user-gesture-required"],
  });

  try {
    const demoTurns = await measureDemo(browser, opts.demoUrl, wavBase64, opts.turns, opts.timeoutMs);
    const omniTurns = await measureOmni(browser, opts.omniUrl, wavBase64, opts.turns, opts.timeoutMs);

    const demoSummary = summarize(demoTurns.map((t) => t.elapsedMs));
    const omniSummary = summarize(omniTurns.map((t) => t.elapsedMs));

    const report = {
      clock: "performance.now()",
      rmsThresholdDb: SPEAKING_OPEN_DB,
      drainSilenceMs: DRAIN_SILENCE_MS,
      turns: opts.turns,
      demo: { url: opts.demoUrl, summary: demoSummary, samples: demoTurns },
      omni: { url: opts.omniUrl, summary: omniSummary, samples: omniTurns },
      deltaMeanMs:
        demoSummary && omniSummary
          ? Number((omniSummary.meanMs - demoSummary.meanMs).toFixed(1))
          : null,
    };

    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(`[comparison] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
