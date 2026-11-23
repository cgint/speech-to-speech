import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { chromium, expect } from "@playwright/test";
import * as realtime from "@openai/agents/realtime";
import { S2sRealtimeClient } from "../s2s-realtime-client.js";

for (const [transport, Transport] of [
  ["websocket", realtime.OpenAIRealtimeWebSocket],
  ["webrtc", realtime.OpenAIRealtimeWebRTC],
]) {
  test(`${transport} forwards raw diarization events and sends live meeting controls`, async () => {
    globalThis.OpenAIAgentsRealtime = realtime;
    const received = [];
    const client = new S2sRealtimeClient({
      transport,
      onDiarizationPrimed: event => received.push(event),
      onSpeakerAttributed: event => received.push(event),
      onDiarizationGateUpdated: event => received.push(event),
    });
    // The constructor checks browser support even though this test only uses
    // the transport's message parser and payload builder.
    const peerConnection = globalThis.RTCPeerConnection;
    globalThis.RTCPeerConnection = class {};
    const sdkTransport = new Transport();
    if (peerConnection) globalThis.RTCPeerConnection = peerConnection;
    else delete globalThis.RTCPeerConnection;
    const sent = [];
    sdkTransport.sendEvent = event => sent.push(event);
    Object.defineProperty(sdkTransport, "status", { value: "connected" });
    sdkTransport.on("*", event => client._onTransportEvent(event));
    client._transport = sdkTransport;
    client._session = new realtime.RealtimeSession(client._buildAgent(), {
      transport: sdkTransport, config: client._sessionConfig(), tracingDisabled: true,
    });
    const events = [
      { type: "speech_to_speech.diarization.primed", speakers: [{ slot: 0, name: "Ada", primed: true }] },
      { type: "speech_to_speech.speaker.attributed", event_id: "event-u1", item_id: "u1", transcript: "One",
        speaker_id: "voice-0", speaker_slot: 0, speakers: ["Ada"], is_background: false,
        loudness_db: -20, filled: true, audio_start_ms: 700, audio_end_ms: 900 },
      { type: "speech_to_speech.diarization.gate_updated", gap_db: 45 },
    ];
    for (const event of events) sdkTransport._onMessage({ data: JSON.stringify(event) });
    assert.deepEqual(received, events);
    client.sendGateUpdate(45);
    assert.deepEqual(sent.at(-1), { type: "speech_to_speech.diarization.gate_update", gap_db: 45 });
    const payload = async () => sdkTransport.buildSessionPayload(await client._session.getInitialSessionConfig());
    assert.equal((await payload()).audio.input.turn_detection.create_response, true);
    client._status = "processing";
    client.setCreateResponse(false);
    assert.equal(sent.at(-1).session.audio.input.turn_detection.create_response, false);
    assert.equal((await payload()).audio.input.turn_detection.create_response, false);
    client._onTransportEvent({ type: "conversation.item.input_audio_transcription.completed", item_id: "u1", transcript: "One" });
    assert.equal(client.status, "connected");
    client.setCreateResponse(true);
    assert.equal((await payload()).audio.input.turn_detection.create_response, true);
    client._onTransportEvent({ type: "input_audio_buffer.speech_started", item_id: "background", audio_start_ms: 1000 });
    client._onTransportEvent({ type: "input_audio_buffer.speech_stopped", item_id: "background", audio_end_ms: 1200 });
    client._onTransportEvent({ type: "conversation.item.input_audio_transcription.completed", item_id: "background", transcript: "Noise" });
    const background = {
      type: "speech_to_speech.speaker.attributed", event_id: "event-background", item_id: "background",
      transcript: "Noise", speaker_id: null, speaker_slot: null, speakers: [], is_background: true,
      loudness_db: null, filled: false, audio_start_ms: 1000, audio_end_ms: 1200,
    };
    sdkTransport._onMessage({ data: JSON.stringify(background) });
    assert.deepEqual(received.at(-1), background);
    assert.equal(client.status, "connected");
  });
}

test("speaker attribution and Canvas cards work in an isolated DOM", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route("http://views.test/**", async route => {
    const name = new URL(route.request().url()).pathname;
    if (name === "/") {
      await route.fulfill({ contentType: "text/html", body: '<div id="lanes"></div><div id="canvas"></div>' });
    } else if (["/ui/speaker-lanes.js", "/ui/canvas.js"].includes(name)) {
      await route.fulfill({ contentType: "text/javascript", body: await readFile(new URL(`..${name}`, import.meta.url)) });
    } else {
      await route.abort();
    }
  });
  await page.goto("http://views.test/");
  await page.evaluate(async () => {
    const { SpeakerLanesView } = await import("/ui/speaker-lanes.js");
    const { CanvasView } = await import("/ui/canvas.js");
    const gates = [];
    const lanes = new SpeakerLanesView(document.querySelector("#lanes"), { onGateChange: gap => gates.push(gap) });
    const canvas = new CanvasView(document.querySelector("#canvas"), { getTurnMeta: id => lanes.getTurnMeta(id) });
    Object.assign(window, { lanes, canvas, gates });

    lanes.setPrimedSpeakers([{ slot: 0, name: "Ada", primed: true }, { slot: 1, name: "Bo", primed: true }]);
    lanes.addTurn({ itemId: "1", text: "Use the new design", role: "user", timestampMs: 7000 });
    lanes.addTurn({ itemId: "1", speakerSlot: 0, speakerId: "p0", audioStartMs: 5000, filled: true, loudnessDb: -23 });
    lanes.addTurn({ itemId: "2", text: "Air conditioner", isBackground: true, speakerSlot: 1 });
    lanes.addTurn({ itemId: "3", text: "Recorded.", role: "assistant" });
  });
  await expect(page.locator(".workspace-pill:visible", { hasText: /^Primed$/ })).toHaveCount(2);
  await expect(page.locator(".speaker-turn")).toHaveCount(3);
  await expect(page.locator(".speaker-lane").first()).toContainText("Use the new design");
  await expect(page.locator(".speaker-turn-text.filled")).toHaveText("Use the new design");
  await expect(page.locator(".speaker-lane").last()).toContainText("Background / unclear");
  await expect(page.locator(".speaker-lane").last()).toContainText("Air conditioner");
  await expect(page.getByText("Assistant", { exact: true })).toBeVisible();
  await expect(page.getByText("-23 dB", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Rename Ada" }).click();
  const name = page.getByRole("textbox", { name: "Speaker name" });
  await name.fill("Ada Lovelace");
  await name.press("Enter");
  assert.deepEqual(await page.evaluate(() => lanes.getTurnMeta("1")), { speaker: "Ada Lovelace", timestampMs: 5000 });
  const gate = page.getByRole("slider", { name: "Loudness Gate" });
  assert.equal(await gate.inputValue(), "35");
  await gate.fill("42");
  assert.deepEqual(await page.evaluate(() => gates), [42]);

  const assistantTurn = page.locator('.speaker-lane-assistant [data-item-id="3"]');
  await page.evaluate(() => {
    lanes.truncateAssistantTurn("3", "");
    lanes.addTurn({ itemId: "3", role: "assistant", text: "Recorded.", sourceItemIds: ["a3"], timestampMs: 8000 });
  });
  await expect(assistantTurn.locator(".speaker-turn-text")).toHaveText("");
  await expect(assistantTurn.getByText("Interrupted", { exact: true })).toBeVisible();
  assert.deepEqual(await page.evaluate(() => lanes.getTurnMeta("a3")), { speaker: "Assistant", timestampMs: 8000 });

  await page.evaluate(() => {
    lanes.truncateAssistantTurn("4", "I'll check.");
    lanes.addTurn({ itemId: "4", role: "assistant", text: "I'll check. The release might be delayed." });
  });
  const earlyInterruption = page.locator('.speaker-lane-assistant [data-item-id="4"]');
  await expect(earlyInterruption.locator(".speaker-turn-text")).toHaveText("I'll check.");
  await expect(earlyInterruption.getByText("Interrupted", { exact: true })).toBeVisible();

  await page.evaluate(() => {
    canvas.addCard({ card_id: "f", kind: "fact", title: "New design", source_item_id: "1", body: "<img src=x onerror=alert(1)>", tags: ["design"] }, "call1");
    canvas.addCard({ kind: "fact", title: "Repeated call" }, "call1");
    canvas.addCard({ card_id: "f", kind: "note", title: "Repeated card ID" }, "call2");
    canvas.updateCard({ card_id: "f", status: "Confirmed", title: "Design approved" }, "update");
    canvas.updateCard({ card_id: "f", title: "Ignored replay" }, "update");
    canvas.addCard({ kind: "diagram", title: "Flow", diagram_type: "mermaid", diagram_code: "flowchart LR\nA[Start] -->|yes| B(Check) -.-> C{Done}" });
    canvas.addCard({ kind: "diagram", title: "Sequence", diagram_type: "mermaid", diagram_code: "sequenceDiagram\nA->>B: Hello\nB-->>A: Hi" });
    canvas.addCard({ kind: "diagram", title: "Unsupported", diagram_type: "mermaid", diagram_code: "pie\n  \"One\": 1" });
    canvas.addCard({ kind: "diagram", title: "SVG", diagram_type: "svg", diagram_code:
      '<svg viewBox="0 0 50 50" onload="alert(1)"><script>alert(1)</script><foreignObject><div xmlns="http://www.w3.org/1999/xhtml">Unsafe</div></foreignObject><a href="javascript:alert(1)"><rect width="20" height="20"/></a><rect width="10" height="10" fill="url(javascript:alert(1))" onclick="alert(1)"/></svg>' });
  });
  await expect(page.locator(".canvas-card")).toHaveCount(5);
  await expect(page.getByText("Design approved")).toBeVisible();
  await expect(page.getByText("Confirmed")).toBeVisible();
  await expect(page.getByText("Ada Lovelace · 00:05")).toBeVisible();
  await expect(page.locator(".canvas-card img")).toHaveCount(0);
  await page.getByRole("button", { name: "Diagrams" }).click();
  await expect(page.locator(".canvas-card:visible")).toHaveCount(4);
  await expect(page.locator(".canvas-card svg")).toHaveCount(3);
  await expect(page.locator("svg text", { hasText: /^yes$/ })).toHaveCount(1);
  await expect(page.locator("svg text", { hasText: /^Hello$/ })).toHaveCount(1);
  await expect(page.locator("svg rect[width='10']")).toHaveCount(1);
  await expect(page.locator(".canvas-card svg :is(script, foreignObject, a, [onclick], [fill^='url']), .canvas-card svg[onload]")).toHaveCount(0);
  await expect(page.locator("pre:visible")).toContainText("pie");
  await page.getByRole("button", { name: "Source", exact: true }).first().click();
  await expect(page.locator("pre:visible").first()).toContainText("flowchart LR");
  await page.evaluate(() => canvas.removeCard({ card_id: "f" }, "remove"));
  await expect(page.locator(".canvas-card")).toHaveCount(4);
  await page.getByRole("button", { name: "Clear" }).click();
  await expect(page.locator(".canvas-card")).toHaveCount(0);
});

test("fenced Mermaid flowcharts and latest speaker provenance", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route("http://views.test/**", async route => {
    const name = new URL(route.request().url()).pathname;
    if (name === "/") return route.fulfill({ contentType: "text/html", body: '<div id="lanes"></div><div id="canvas"></div>' });
    return route.fulfill({ contentType: "text/javascript", body: await readFile(new URL(`..${name}`, import.meta.url)) });
  });
  await page.goto("http://views.test/");
  await page.evaluate(async () => {
    const { SpeakerLanesView } = await import("/ui/speaker-lanes.js");
    const { CanvasView } = await import("/ui/canvas.js");
    const lanes = new SpeakerLanesView(document.querySelector("#lanes"));
    lanes.setPrimedSpeakers([{ slot: 0, name: "Ada" }, { slot: 1, name: "Bo" }]);
    lanes.addTurn({ itemId: "one", text: "First", speakerSlot: 0, timestampMs: 1000 });
    lanes.addTurn({ itemId: "two", text: "Second", speakerSlot: 1, timestampMs: 2000 });
    lanes.addTurn({ itemId: "pending", text: "Awaiting attribution", timestampMs: 3000 });
    lanes.addTurn({ itemId: "assistant", role: "assistant", text: "Acknowledged" });
    const canvas = new CanvasView(document.querySelector("#canvas"), { getTurnMeta: id => lanes.getTurnMeta(id), getLatestTurnMeta: () => lanes.getLatestTurnMeta() });
    canvas.addCard({ kind: "diagram", title: "Flow", diagram_code: '```mermaid\ngraph TD\nsubgraph Process\nA([Start]) -- approved --> B[Finish]\nend\nstyle A fill:#fff\n```' });
    canvas.addCard({ kind: "diagram", title: "Unfenced", diagram_code: "graph TD\nX[One] --> Y([Two])" });
  });
  await expect(page.locator(".canvas-card svg.mermaid-diagram")).toHaveCount(2);
  await expect(page.locator(".canvas-card pre:visible")).toHaveCount(0);
  await expect(page.locator("svg text", { hasText: /^approved$/ })).toHaveCount(1);
  await expect(page.locator(".canvas-provenance")).toHaveText(["Bo · 00:02", "Bo · 00:02"]);
});

test("header-less Mermaid flowcharts render with default direction", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route("http://views.test/**", async route => {
    const name = new URL(route.request().url()).pathname;
    if (name === "/") return route.fulfill({ contentType: "text/html", body: '<div id="canvas"></div>' });
    return route.fulfill({ contentType: "text/javascript", body: await readFile(new URL(`..${name}`, import.meta.url)) });
  });
  await page.goto("http://views.test/");
  await page.evaluate(async () => {
    const { CanvasView } = await import("/ui/canvas.js");
    const canvas = new CanvasView(document.querySelector("#canvas"));
    canvas.addCard({ kind: "diagram", title: "Bare", diagram_code: "A --> B" });
    canvas.addCard({ kind: "diagram", title: "Chained", diagram_type: "mermaid", diagram_code: "A --> B\nB --> C" });
    canvas.addCard({ kind: "diagram", title: "Semicolon", diagram_code: "A --> B; B --> C" });
    canvas.addCard({ kind: "diagram", title: "Plain word", diagram_code: "Done" });
    canvas.addCard({ kind: "diagram", title: "Markdown link", diagram_code: "[docs](http://x)" });
  });
  await expect(page.locator(".canvas-card")).toHaveCount(5);
  await expect(page.locator(".canvas-card svg.mermaid-diagram")).toHaveCount(3);
  const [bare, chained, semicolon, plain, link] = await page.locator(".canvas-card").all();
  await expect(bare.locator("svg rect")).toHaveCount(2);
  await expect(chained.locator("svg rect")).toHaveCount(3);
  await expect(semicolon.locator("svg rect")).toHaveCount(3);
  await expect(plain.locator("pre:visible")).toHaveCount(1);
  await expect(plain.locator("pre")).toContainText("Done");
  await expect(link.locator("pre:visible")).toHaveCount(1);
  await expect(link.locator("pre")).toContainText("[docs](http://x)");
});
