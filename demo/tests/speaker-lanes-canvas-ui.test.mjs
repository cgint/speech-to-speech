import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { chromium, expect } from "@playwright/test";

const root = path.resolve(import.meta.dirname, "..");

test("the conversation drawer attributes turns and executes offline Canvas tools in meeting mode", { timeout: 30_000 }, async (t) => {
  const server = createServer(async (req, res) => {
    const name = new URL(req.url, "http://localhost").pathname;
    if (name.startsWith("/api/") || name.endsWith("/capabilities")) {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ allowDirect: true, search: true, startupGreeting: "Greet the user." }));
      return;
    }
    const asset = name === "/vendor/openai-realtime-agents.umd.js"
      ? "/node_modules/@openai/agents-realtime/dist/bundle/openai-realtime-agents.umd.js"
      : name === "/" ? "/index.html" : name;
    const file = path.resolve(root, `.${asset}`);
    if (!file.startsWith(root + path.sep)) { res.writeHead(403).end(); return; }
    try {
      const mime = { ".js": "text/javascript", ".css": "text/css", ".html": "text/html" };
      res.setHeader("Content-Type", mime[path.extname(file)] || "application/octet-stream");
      res.end(await readFile(file));
    } catch { res.writeHead(404).end(); }
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const browser = await chromium.launch({
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
  });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1024, height: 768 }, reducedMotion: "reduce" });
  await page.route("https://**/*", route => route.abort());
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const sent = [];
  let connection;
  let sequence = 0;
  function emit(event) {
    connection.send(JSON.stringify({ event_id: `event-${++sequence}`, ...event }));
  }
  await page.routeWebSocket("**/v1/realtime", socket => {
    connection = socket;
    socket.onMessage(raw => {
      const event = JSON.parse(raw);
      if (event.type !== "input_audio_buffer.append") sent.push(event);
      if (event.type === "session.update") emit({ type: "session.updated", session: event.session });
    });
  });
  await page.addInitScript(() => {
    localStorage.setItem("s2s.ws.directUrl", location.origin);
    localStorage.setItem("s2s.audio.localVad", "off");
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const drawer = page.locator("#chat-panel");
  const app = page.locator("#app");
  const stageCanvas = page.locator("#stage-canvas");
  const toggle = page.getByRole("button", { name: "Conversation history" });
  const close = page.locator("#chat-panel-close");
  await expect(app).not.toHaveClass(/has-canvas/);
  await expect(stageCanvas).toBeHidden();
  await expect(drawer).toHaveJSProperty("inert", true);
  await toggle.click();
  await expect(drawer).toHaveJSProperty("inert", false);
  const history = page.getByRole("tab", { name: "History" });
  const lanes = page.getByRole("tab", { name: "Lanes" });
  const canvas = page.getByRole("tab", { name: "Canvas" });
  await expect(history).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".chat-panel-inner")).toHaveCSS("width", "360px");

  const listenOnly = page.getByRole("checkbox", { name: "Listen Only (Meeting)" });
  const askNow = page.getByRole("button", { name: "Ask Now" });
  await expect(askNow).toBeDisabled();
  await listenOnly.check();
  await close.click();
  await expect(drawer).toHaveJSProperty("inert", true);
  await expect(toggle).toBeFocused();
  await page.locator("#main-circle").click();
  await expect.poll(() => sent.find(e => e.type === "session.update")?.session.audio.input.turn_detection.create_response).toBe(false);
  const toolNames = sent.find(e => e.type === "session.update").session.tools.map(tool => tool.name);
  assert.deepEqual(toolNames, ["web_search", "camera_snapshot", "canvas_add_card", "canvas_update_card", "canvas_remove_card"]);
  await toggle.click();
  await expect(askNow).toBeEnabled();
  assert.equal(sent.some(e => e.type === "response.create" || e.type === "conversation.item.create"), false);

  emit({ type: "speech_to_speech.diarization.primed", speakers: [{ slot: 0, name: "Rosa", primed: true }, { slot: 1, name: "Kai", primed: true }] });
  emit({ type: "input_audio_buffer.speech_started", item_id: "u1", audio_start_ms: 10100 });
  emit({ type: "input_audio_buffer.speech_stopped", item_id: "u1", audio_end_ms: 11100 });
  emit({ type: "conversation.item.input_audio_transcription.completed", item_id: "u1", content_index: 0, transcript: "Ship on Friday." });
  await expect(page.locator("#chat-history")).toContainText("Ship on Friday.");
  emit({ type: "speech_to_speech.speaker.attributed", item_id: "u1", transcript: "Ship on Friday.", speaker_id: "voice-0",
    speaker_slot: 0, speakers: ["Rosa"], is_background: false, loudness_db: null, filled: false, audio_start_ms: 10100, audio_end_ms: 11100 });
  emit({ type: "speech_to_speech.speaker.attributed", item_id: "u2", transcript: "Background noise", speaker_id: null,
    speaker_slot: null, speakers: [], is_background: true, loudness_db: -47, filled: false, audio_start_ms: null, audio_end_ms: null });
  await expect(page.locator("#lanes-count")).toHaveText("2");
  await expect(page.locator("#lanes-count")).toHaveClass(/unread/);
  await lanes.click();
  await expect(page.locator(".chat-panel-inner")).toHaveCSS("width", "760px");
  await expect(page.locator(".speaker-lane").filter({ hasText: "Rosa" })).toContainText("00:10Ship on Friday.");
  await expect(page.locator(".speaker-lane").filter({ hasText: "Kai" })).toContainText("Primed");
  await expect(page.locator(".speaker-lane-background")).toContainText("Background noise");
  await expect(page.locator("#speaker-lanes .speaker-turn")).toHaveCount(2);
  await expect(page.locator("#lanes-count")).not.toHaveClass(/unread/);
  await page.getByRole("slider", { name: "Loudness Gate" }).fill("40");
  await expect.poll(() => sent.find(e => e.type === "speech_to_speech.diarization.gate_update")?.gap_db).toBe(40);
  emit({ type: "speech_to_speech.diarization.gate_updated", gap_db: 41 });
  await expect(page.getByRole("slider", { name: "Loudness Gate" })).toHaveValue("41");

  await expect(askNow).toBeEnabled();
  await askNow.click();
  await expect.poll(() => sent.filter(e => e.type === "response.create").length).toBe(1);
  const responseId = "response-meeting";
  emit({ type: "response.created", response: { id: responseId, status: "in_progress", output: [] } });
  const items = [
    { kind: "fact", title: "Friday shipment", source_item_id: "u1", body: "Ship the release." },
    { kind: "diagram", title: "Release steps", diagram_type: "mermaid", diagram_code: "graph TD\nA[Build] --> B[Ship]", source_item_id: "a1" },
    { kind: "diagram", title: "Release marker", diagram_type: "svg", diagram_code:
      '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="40" onload="window.pwned=true"><script>window.pwned=true</script><circle cx="20" cy="20" r="15" fill="rebeccapurple" onclick="window.pwned=true"/></svg>' },
  ].map((args, index) => ({
    type: "function_call", status: "completed", id: `tool-${index}`, call_id: `call-${index}`,
    name: "canvas_add_card", arguments: JSON.stringify(args),
  }));
  items.forEach((item, output_index) => emit({ type: "response.output_item.done", response_id: responseId, output_index, item }));
  const reply = { id: "a1", type: "message", role: "assistant", status: "completed",
    content: [{ type: "output_audio", transcript: "Here is the release checklist." }] };
  emit({ type: "response.output_audio_transcript.done", response_id: responseId, item_id: reply.id,
    output_index: items.length, content_index: 0, transcript: reply.content[0].transcript });
  const assistantTurn = page.locator(".speaker-lane-assistant .speaker-turn");
  const assistantText = assistantTurn.locator(".speaker-turn-text");
  await expect(assistantText).toHaveText("Here is the release checklist.");
  emit({ type: "response.done", response: { id: responseId, status: "completed", output: [...items, reply] } });
  emit({ type: "conversation.item.retrieved", item: { ...reply, status: "incomplete",
    content: [{ type: "output_audio", transcript: "Here is the" }] } });
  await expect(assistantText).toHaveText("Here is the");
  await expect(assistantTurn.getByText("Interrupted", { exact: true })).toBeVisible();
  await expect(page.locator("#canvas-count")).toHaveText("3");
  await expect(page.locator("#canvas-count")).toHaveClass(/unread/);
  await expect(app).toHaveClass(/has-canvas/);
  await expect(stageCanvas).toBeVisible();
  await canvas.click();
  await expect(page.getByRole("tabpanel", { name: "Canvas" })).toBeVisible();
  await expect(page.getByText("Rosa · 00:10")).toHaveCount(2);
  await expect(page.getByText(/^Assistant · \d\d:\d\d$/)).toBeVisible();
  await expect(page.locator("svg.mermaid-diagram rect")).toHaveCount(2);
  await expect(page.locator(".mermaid-diagram")).toContainText("Ship");
  await expect(page.locator(".canvas-card svg circle")).toHaveCount(1);
  await expect(page.locator(".canvas-card svg script, .canvas-card svg[onload], .canvas-card svg [onclick]")).toHaveCount(0);
  assert.equal(await page.evaluate(() => window.pwned), undefined);
  await expect.poll(() => sent.filter(e => e.type === "conversation.item.create" && e.item.type === "function_call_output")
    .map(e => e.item.call_id)).toEqual(["call-0", "call-1", "call-2"]);

  await lanes.click();
  await page.getByRole("button", { name: "Rename Rosa" }).click();
  const speakerName = page.getByRole("textbox", { name: "Speaker name" });
  await speakerName.fill("Rosa Park");
  await speakerName.press("Enter");
  await canvas.click();
  await expect(page.getByText("Rosa Park · 00:10")).toHaveCount(2);
  await page.setViewportSize({ width: 360, height: 768 });
  await expect(page.locator(".chat-panel-inner")).toHaveCSS("width", "360px");
  await page.setViewportSize({ width: 1024, height: 768 });
  await canvas.press("Home");
  await expect(history).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".chat-panel-inner")).toHaveCSS("width", "360px");
  await expect(page.locator("#chat-history .hist-msg.tool").filter({ hasText: "canvas_add_card" })).toHaveCount(3);
  await listenOnly.uncheck();
  await expect.poll(() => sent.filter(e => e.type === "session.update").at(-1)?.session.audio.input.turn_detection.create_response).toBe(true);

  await history.focus();
  await expect(history).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(drawer).toHaveJSProperty("inert", true);
  await expect(toggle).toBeFocused();
  await close.evaluate(button => button.focus());
  await expect(toggle).toBeFocused();
  await expect(stageCanvas.locator(".canvas-card")).toHaveCount(3);
  await stageCanvas.getByRole("button", { name: "Clear" }).click();
  await expect(app).not.toHaveClass(/has-canvas/);
  await expect(stageCanvas).toBeHidden();

  assert.deepEqual(errors, []);
  await page.close();
});
