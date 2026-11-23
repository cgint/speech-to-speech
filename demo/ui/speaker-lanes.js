/**
 * @typedef {{slot: number, name?: string, primed?: boolean}} Speaker
 * @typedef {Object} Turn
 * @property {string} [itemId]
 * @property {string[]} [sourceItemIds] Protocol item IDs for a grouped assistant response.
 * @property {string | number | null} [speakerId]
 * @property {number | null} [speakerSlot]
 * @property {string[]} [speakerNames]
 * @property {"user" | "assistant"} [role]
 * @property {string} [text]
 * @property {string} [heardText] Corrected assistant transcript, including an empty reply.
 * @property {boolean} [isBackground]
 * @property {number | null} [loudnessDb]
 * @property {boolean} [filled]
 * @property {number | null} [audioStartMs]
 * @property {number | null} [audioEndMs]
 * @property {number} [timestampMs]
 */

const SPEAKER_COLORS = ["var(--voice-user)", "var(--success)", "var(--processing)", "var(--error)"];

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

export function formatTimestamp(ms) {
  const seconds = Math.floor(Math.max(0, ms) / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

export class SpeakerLanesView {
  constructor(root, { onGateChange, onChange } = {}) {
    this.onChange = onChange;
    this.turns = new Map();
    this.pendingTurns = new Map();
    this.sourceTurns = new Map();
    this.lanes = new Map();
    this.speakerKeys = new Map();
    this.nextTurn = 0;
    this.nextColor = 0;

    const gate = element("label", "workspace-toolbar speaker-gate");
    this.gateInput = element("input", "speaker-gate-slider");
    Object.assign(this.gateInput, { type: "range", min: "10", max: "60", step: "1", value: "35" });
    this.gateInput.setAttribute("aria-label", "Loudness Gate");
    this.gateValue = element("span", "workspace-pill");
    gate.append(element("span", "workspace-label", "Loudness Gate"), this.gateInput, this.gateValue);
    this.setGateGap(35);
    this.gateInput.addEventListener("input", () => this.setGateGap(this.gateInput.valueAsNumber));
    this.gateInput.addEventListener("change", () => onGateChange?.(this.gateInput.valueAsNumber));

    this.grid = element("div", "speaker-lanes-grid");
    this.empty = element("p", "workspace-empty", "Speaker lanes appear when someone speaks.");
    root.replaceChildren(gate, this.empty, this.grid);
  }

  setGateGap(gapDb) {
    if (!Number.isFinite(gapDb)) return;
    this.gateInput.value = String(gapDb);
    this.gateValue.textContent = `${this.gateInput.value} dB`;
  }

  reset() {
    this.turns.clear();
    this.pendingTurns.clear();
    this.sourceTurns.clear();
    this.lanes.clear();
    this.speakerKeys.clear();
    this.nextTurn = 0;
    this.nextColor = 0;
    this.grid.replaceChildren();
    this.empty.hidden = false;
    this.onChange?.(0, false);
  }

  /** @param {Speaker[]} speakers */
  setPrimedSpeakers(speakers) {
    if (!Array.isArray(speakers)) return;
    for (const speaker of speakers) {
      if (!Number.isInteger(speaker?.slot) || speaker.slot < 0) continue;
      const lane = this._lane({ speakerSlot: speaker.slot });
      if (speaker.name?.trim()) lane.serverName = speaker.name.trim();
      if (speaker.primed !== undefined) lane.primed = speaker.primed === true;
      this._updateLane(lane);
    }
    this.onChange?.(this.turns.size, false);
  }

  /** @param {Turn} turn */
  addTurn(turn) {
    const key = turn.itemId || Symbol();
    const previous = this.turns.get(key);
    const data = { ...this.pendingTurns.get(key), ...previous?.data };
    for (const [field, value] of Object.entries(turn)) {
      if (value !== undefined) data[field] = value;
    }
    const interrupted = data.heardText !== undefined;
    const text = data.heardText ?? data.text;
    // Retain attribution if the ordinary transcript arrives after it.
    if (!interrupted && !text?.trim()) {
      if (turn.itemId && !previous) this.pendingTurns.set(key, data);
      return;
    }
    this.pendingTurns.delete(key);
    const lane = this._lane(data);
    if (data.role !== "assistant" && !data.isBackground && data.speakerNames?.length === 1) {
      const [name] = data.speakerNames;
      if (name && !/^speaker_\d+$/.test(name)) lane.serverName = name;
    }
    const paragraph = previous?.paragraph ?? element("p", "speaker-turn");
    const order = previous?.order ?? this.nextTurn++;
    paragraph.dataset.order = String(order);
    if (data.itemId) paragraph.dataset.itemId = data.itemId;
    const time = element("time", "speaker-turn-time", formatTimestamp(this._timestamp(data) ?? 0));
    const content = element("span", "speaker-turn-text", text);
    content.classList.toggle("filled", data.filled === true);
    paragraph.replaceChildren(time, content);
    if (interrupted) paragraph.append(element("span", "speaker-turn-note", "Interrupted"));
    if (Number.isFinite(data.loudnessDb)) {
      paragraph.append(element("span", "workspace-pill", `${Math.round(data.loudnessDb)} dB`));
    }
    if (previous?.lane !== lane) {
      const next = [...lane.body.children].find(child => Number(child.dataset.order) > order);
      lane.body.insertBefore(paragraph, next ?? null);
      if (previous) this._updateLane(previous.lane);
    }
    this.turns.set(key, { data, paragraph, order, lane });
    for (const sourceId of turn.sourceItemIds ?? []) this.sourceTurns.set(sourceId, key);
    this._updateLane(lane);
    this.onChange?.(this.turns.size, !previous);
  }

  /** @param {string} itemId @param {string} heardText @param {number} [timestampMs] */
  truncateAssistantTurn(itemId, heardText, timestampMs) {
    this.addTurn({
      itemId, role: "assistant", heardText,
      timestampMs: this.turns.get(itemId)?.data.timestampMs ?? timestampMs,
    });
  }

  getTurnMeta(itemId) {
    const turn = this.turns.get(itemId) ?? this.turns.get(this.sourceTurns.get(itemId));
    if (!turn) return null;
    return { speaker: this._speakerName(turn.lane), timestampMs: this._timestamp(turn.data) };
  }

  getLatestTurnMeta() {
    let latestAttributed = null;
    let latestUser = null;
    let latestAny = null;
    for (const turn of this.turns.values()) {
      if (turn.data.isBackground) continue;
      if (!latestAny || turn.order > latestAny.order) latestAny = turn;
      if (turn.data.role !== "assistant" && (!latestUser || turn.order > latestUser.order)) {
        latestUser = turn;
      }
      if (turn.data.role !== "assistant" && (Number.isInteger(turn.data.speakerSlot) && turn.data.speakerSlot >= 0 || turn.data.speakerId != null && turn.data.speakerId !== "" || turn.data.speakerNames?.length) && (!latestAttributed || turn.order > latestAttributed.order)) {
        latestAttributed = turn;
      }
    }
    const chosen = latestAttributed ?? latestUser ?? latestAny;
    if (!chosen) return null;
    return {
      itemId: typeof chosen.data.itemId === "string" ? chosen.data.itemId : undefined,
      speaker: this._speakerName(chosen.lane),
      timestampMs: this._timestamp(chosen.data),
    };
  }

  _timestamp(turn) {
    return turn.audioStartMs ?? turn.timestampMs ?? null;
  }

  _speakerName(lane) {
    return lane.manualName || lane.serverName || lane.defaultName;
  }

  /** @param {Turn} turn */
  _lane({ role, isBackground, speakerId, speakerSlot, speakerNames }) {
    const hasSlot = Number.isInteger(speakerSlot) && speakerSlot >= 0;
    const hasId = speakerId != null && speakerId !== "";
    let key = "user";
    if (role === "assistant") key = "assistant";
    else if (isBackground === true) key = "background";
    else if (hasSlot) {
      key = `slot:${speakerSlot}`;
      if (hasId) this.speakerKeys.set(speakerId, key);
    } else if (hasId) key = this.speakerKeys.get(speakerId) ?? `id:${speakerId}`;
    else if (speakerNames?.length > 1) key = `group:${JSON.stringify([...speakerNames].sort())}`;

    if (this.lanes.has(key)) return this.lanes.get(key);
    const speaker = key.startsWith("slot:") || key.startsWith("id:");
    const background = key === "background";
    const assistant = key === "assistant";
    const group = key.startsWith("group:");
    const defaultName = background ? "Background / unclear" : assistant ? "Assistant"
      : group ? speakerNames.map(name => name.replace(/^speaker_(\d+)$/, (_, slot) => `Speaker ${Number(slot) + 1}`)).join(", ")
      : speaker ? `Speaker ${hasSlot ? speakerSlot + 1 : speakerId}` : "You";
    const section = element("section", "speaker-lane");
    section.classList.toggle("speaker-lane-background", background);
    section.classList.toggle("speaker-lane-assistant", assistant);
    section.style.order = background ? "99" : assistant ? "98" : "0";
    const colorIndex = hasSlot ? speakerSlot : this.nextColor;
    const color = background ? "var(--text-faint)" : assistant ? "var(--voice-assistant)"
      : SPEAKER_COLORS[colorIndex % SPEAKER_COLORS.length];
    if ((speaker || group) && !hasSlot) this.nextColor++;
    section.style.setProperty("--lane-color", color);

    const heading = element("h4", "speaker-lane-heading");
    const renameable = !background && !assistant;
    const title = element(renameable ? "button" : "span", "speaker-lane-title", defaultName);
    const pill = element("span", "workspace-pill", "Primed");
    const body = element("div", "speaker-lane-body");
    heading.append(element("span", "speaker-lane-dot"), title, pill);
    section.append(heading, body);

    const lane = { section, title, pill, body, defaultName, renameable, primed: false };
    if (renameable) {
      title.type = "button";
      title.addEventListener("click", () => this._rename(lane));
    }
    this.lanes.set(key, lane);
    return lane;
  }

  _updateLane(lane) {
    const name = this._speakerName(lane);
    lane.title.textContent = name;
    if (lane.renameable) lane.title.setAttribute("aria-label", `Rename ${name}`);
    lane.pill.hidden = !lane.primed;
    if (lane.primed || lane.body.childElementCount) {
      if (!lane.section.parentNode) {
        const next = [...this.grid.children].find(node => Number(node.style.order) > Number(lane.section.style.order));
        this.grid.insertBefore(lane.section, next ?? null);
      }
    } else {
      lane.section.remove();
    }
    this.empty.hidden = this.grid.childElementCount > 0;
  }

  _rename(lane) {
    const input = element("input", "speaker-lane-name");
    input.type = "text";
    input.value = this._speakerName(lane);
    input.setAttribute("aria-label", "Speaker name");
    lane.title.replaceWith(input);
    let finished = false;
    const finish = (save, focus) => {
      if (finished || !input.isConnected) return;
      finished = true;
      const name = input.value.trim();
      if (save && name) lane.manualName = name;
      input.replaceWith(lane.title);
      this._updateLane(lane);
      if (focus) lane.title.focus();
      if (save && name) this.onChange?.(this.turns.size, false);
    };
    input.addEventListener("blur", () => finish(true, false));
    input.addEventListener("keydown", event => {
      if (!["Enter", "Escape"].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      finish(event.key === "Enter", true);
    });
    input.select();
    input.focus();
  }
}
