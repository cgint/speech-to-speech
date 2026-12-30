import { formatTimestamp } from "./speaker-lanes.js";

const KINDS = {
  fact: ["Fact", "Facts"],
  decision: ["Decision", "Decisions"],
  action_item: ["Action item", "Actions"],
  diagram: ["Diagram", "Diagrams"],
  note: ["Note", "Notes"],
};
const SVG_NS = "http://www.w3.org/2000/svg";
const MAX_SOURCE_LENGTH = 64_000;

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(className, label) {
  return Object.assign(element("button", className, label), { type: "button" });
}

export class CanvasView {
  constructor(root, { getTurnMeta, getLatestTurnMeta, onChange } = {}) {
    this.root = root;
    this.getTurnMeta = getTurnMeta;
    this.getLatestTurnMeta = getLatestTurnMeta;
    this.onChange = onChange;
    this.cards = new Map();
    this.calls = new Map();
    this.filter = "all";
    this.nextCard = 0;

    this.shell = element("div", "canvas-shell");
    const toolbar = element("div", "workspace-toolbar canvas-toolbar");
    const filters = element("div", "canvas-filters");
    filters.setAttribute("role", "group");
    filters.setAttribute("aria-label", "Filter Canvas cards");
    this.filters = new Map();
    for (const [kind, label] of [["all", "All"], ...Object.entries(KINDS).map(([key, [, label]]) => [key, label])]) {
      const chip = button("workspace-chip", label);
      chip.addEventListener("click", () => {
        this.filter = kind;
        this._updateFilter();
      });
      filters.append(chip);
      this.filters.set(kind, chip);
    }
    this.count = element("span", "workspace-label canvas-count");
    this.count.setAttribute("aria-live", "polite");
    this.clearButton = button("workspace-chip", "Clear");
    this.clearButton.addEventListener("click", () => this.clear());
    toolbar.append(filters, this.count, this.clearButton);
    this.empty = element("p", "workspace-empty");
    this.list = element("div", "canvas-cards");
    this.shell.replaceChildren(toolbar, this.empty, this.list);
    root.replaceChildren(this.shell);
    this._updateFilter();
  }

  mountTo(container) {
    if (container && this.shell.parentElement !== container) {
      container.replaceChildren(this.shell);
      this.root = container;
    }
  }

  reset() {
    this.calls.clear();
    this.filter = "all";
    this.nextCard = 0;
    this.clear(false);
  }

  clear(unread = true) {
    this.cards.clear();
    this.list.replaceChildren();
    this._updateFilter();
    this.onChange?.(0, unread);
  }

  addCard(args, callId) {
    return this._once(callId, () => {
      const { kind, title } = args;
      if (!Object.hasOwn(KINDS, kind) || typeof title !== "string" || !title.trim()) {
        return { error: "A valid kind and a non-empty title are required." };
      }
      let id = typeof args.card_id === "string" ? args.card_id.trim() : "";
      if (!id) {
        do { id = `card-${++this.nextCard}`; } while (this.cards.has(id));
      }
      if (this.cards.has(id)) return { card_id: id, duplicate: true };

      const card = { ...args, kind, title, card_id: id };
      if (!card.source_item_id && !card.speaker) {
        const latest = this.getLatestTurnMeta?.();
        if (latest) {
          if (latest.itemId) card.source_item_id = latest.itemId;
          else if (latest.speaker) card.speaker = latest.speaker;
          if (card.timestamp_ms == null && Number.isFinite(latest.timestampMs)) {
            card.timestamp_ms = latest.timestampMs;
          }
        }
      }
      const article = element("article", `canvas-card canvas-card-${kind}`);
      article.dataset.cardId = id;
      const footer = element("footer", "canvas-provenance");
      this.cards.set(id, { card, article, footer });
      this._renderCard(this.cards.get(id));
      this.list.append(article);
      this._changed();
      return { card_id: id, added: true };
    });
  }

  updateCard(args, callId) {
    return this._once(callId, () => {
      const entry = this.cards.get(args.card_id);
      if (!entry) return { error: "Card not found." };
      for (const field of ["title", "body", "diagram_code", "status", "tags"]) {
        if (Object.hasOwn(args, field)) entry.card[field] = args[field];
      }
      this._renderCard(entry);
      this._changed();
      return { card_id: args.card_id, updated: true };
    });
  }

  removeCard(args, callId) {
    return this._once(callId, () => {
      const entry = this.cards.get(args.card_id);
      if (!entry) return { error: "Card not found." };
      entry.article.remove();
      this.cards.delete(args.card_id);
      this._changed();
      return { card_id: args.card_id, removed: true };
    });
  }

  refreshProvenance() {
    for (const { card, footer } of this.cards.values()) {
      if (card.source_item_id) this._renderProvenance(card, footer);
    }
  }

  _once(callId, execute) {
    if (callId && this.calls.has(callId)) return this.calls.get(callId);
    const result = execute();
    if (callId) this.calls.set(callId, result);
    return result;
  }

  _changed() {
    this._updateFilter();
    this.onChange?.(this.cards.size, true);
  }

  _updateFilter() {
    for (const [kind, chip] of this.filters) {
      chip.setAttribute("aria-pressed", String(kind === this.filter));
    }
    let shown = 0;
    for (const { card, article } of this.cards.values()) {
      article.hidden = this.filter !== "all" && card.kind !== this.filter;
      if (!article.hidden) shown++;
    }
    const total = this.cards.size;
    this.count.textContent = shown === total
      ? `${total} ${total === 1 ? "card" : "cards"}`
      : `${shown} of ${total} cards`;
    this.clearButton.disabled = total === 0;
    this.empty.hidden = shown > 0;
    this.empty.textContent = total ? "No cards match this filter." : "Canvas cards appear when the assistant adds them.";
  }

  _renderProvenance(card, footer) {
    const meta = card.source_item_id ? this.getTurnMeta?.(card.source_item_id) : null;
    const speaker = meta?.speaker || card.speaker || "Unknown";
    const timestamp = meta?.timestampMs ?? card.timestamp_ms;
    footer.textContent = Number.isFinite(timestamp) ? `${speaker} · ${formatTimestamp(timestamp)}` : speaker;
  }

  _renderCard({ card, article, footer }) {
    const header = element("div", "canvas-card-header");
    header.append(element("span", "workspace-pill canvas-kind", KINDS[card.kind][0]));
    if (card.status) header.append(element("span", "workspace-pill canvas-status", card.status));
    article.replaceChildren(header, element("h4", "canvas-title", card.title));
    if (card.body) article.append(element("p", "canvas-body", card.body));
    if (typeof card.diagram_code === "string" && card.diagram_code.trim()) {
      article.append(renderDiagram(card.diagram_type, card.diagram_code));
    }
    if (Array.isArray(card.tags) && card.tags.length) {
      const tags = element("div", "canvas-tags");
      for (const tag of card.tags) {
        if (typeof tag === "string") tags.append(element("span", "workspace-pill", tag));
      }
      article.append(tags);
    }
    this._renderProvenance(card, footer);
    article.append(footer);
  }
}

function svgElement(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

const SAFE_SVG_ELEMENTS = new Set([
  "svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
  "text", "tspan", "title", "desc",
]);
const SAFE_SVG_ATTRIBUTES = new Set([
  "viewBox", "width", "height", "preserveAspectRatio", "x", "y", "x1", "x2", "y1", "y2", "dx", "dy",
  "cx", "cy", "r", "rx", "ry", "points", "d", "transform", "opacity", "fill-rule", "clip-rule",
  "fill-opacity", "stroke-opacity", "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-dasharray",
  "stroke-dashoffset", "text-anchor", "dominant-baseline", "font-size", "font-weight",
]);
const SAFE_PAINT = /^(?:[a-z]+|#[a-f0-9]{3,8}|(?:rgb|rgba|hsl|hsla)\([\d.%+,\s/-]+\))$/i;

function sanitizeSvg(code) {
  if (code.length > MAX_SOURCE_LENGTH || /<!DOCTYPE/i.test(code)) return null;
  // Parse into an inert XML document and rebuild only the supported SVG nodes.
  const source = new DOMParser().parseFromString(code, "image/svg+xml").documentElement;
  if (source.localName !== "svg" || ![null, SVG_NS].includes(source.namespaceURI)) return null;
  function copy(node, depth) {
    if (depth > 32 || !SAFE_SVG_ELEMENTS.has(node.localName) ||
        ![null, SVG_NS].includes(node.namespaceURI)) return null;
    const clean = svgElement(node.localName);
    for (const attribute of node.attributes) {
      if (attribute.namespaceURI) continue;
      const { name, value } = attribute;
      if (SAFE_SVG_ATTRIBUTES.has(name) ||
          (["fill", "stroke", "color"].includes(name) && SAFE_PAINT.test(value.trim()))) {
        clean.setAttribute(name, value);
      }
    }
    for (const child of node.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) clean.append(child.textContent);
      else if (child.nodeType === Node.ELEMENT_NODE) {
        const safeChild = copy(child, depth + 1);
        if (safeChild) clean.append(safeChild);
      }
    }
    return clean;
  }
  return copy(source, 0);
}

function normalizeDiagramCode(code) {
  let text = String(code ?? "").trim();
  const fenced = /^```(?:mermaid|svg)?\s*\r?\n?([\s\S]*?)\r?\n?```$/i.exec(text);
  if (fenced) text = fenced[1].trim();
  if (!text.includes("\n") && text.includes("\\n")) {
    text = text.replace(/\\n/g, "\n");
  }
  return text;
}

function resolveDiagramType(type, code) {
  const normalized = typeof type === "string" ? type.trim().toLowerCase() : "";
  if (normalized === "svg" || normalized === "mermaid") return normalized;
  if (/^<svg\b/i.test(code)) return "svg";
  if (/^(?:flowchart|graph|sequenceDiagram)\b/i.test(code)) return "mermaid";
  return normalized || "mermaid";
}

function renderDiagram(type, rawCode) {
  const code = normalizeDiagramCode(rawCode);
  const resolvedType = resolveDiagramType(type, code);
  const wrapper = element("div", "canvas-diagram");
  const diagram = resolvedType === "svg"
    ? sanitizeSvg(code)
    : resolvedType === "mermaid"
      ? renderMermaid(code)
      : null;
  const source = element("pre", "canvas-diagram-source");
  source.append(element("code", "", code));
  if (diagram) {
    diagram.setAttribute("role", "img");
    diagram.setAttribute("aria-label", diagram.querySelector("title")?.textContent || "Diagram");
    const viewport = element("div", "canvas-diagram-viewport");
    viewport.append(diagram);
    wrapper.append(viewport);
    source.hidden = true;
    if (resolvedType === "mermaid") {
      const toggle = button("workspace-chip canvas-source-toggle", "Source");
      toggle.setAttribute("aria-expanded", "false");
      toggle.addEventListener("click", () => {
        source.hidden = !source.hidden;
        toggle.setAttribute("aria-expanded", String(!source.hidden));
      });
      wrapper.append(toggle);
    }
  }
  if (resolvedType !== "svg" || !diagram) wrapper.append(source);
  return wrapper;
}

const FLOW_IGNORED_LINE = /^(?:subgraph\b.*|end\b|direction\s+\w+|style\b.*|classDef\b.*|class\b.*|linkStyle\b.*|click\b.*)$/i;

function renderMermaid(code) {
  if (code.length > MAX_SOURCE_LENGTH) return null;
  const lines = code.split(/\r?\n/).map(line => line.trim()).filter(line => line && !line.startsWith("%%"));
  const header = lines[0];
  if (/^sequenceDiagram\b/i.test(header ?? "")) return renderSequence(lines.slice(1));
  const graph = /^(?:flowchart|graph)\s+(TD|TB|BT|LR|RL)\b\s*;?\s*(.*)$/i.exec(header ?? "");
  let statements;
  let dir;
  if (graph) {
    statements = lines.slice(1);
    dir = graph[1];
    if (graph[2]) statements.unshift(graph[2]);
  } else if (/^(?:flowchart|graph)\s*;?$/i.test(header ?? "")) {
    statements = lines.slice(1);
    dir = "TD";
  } else if (/^(?:classDiagram|stateDiagram|erDiagram|gantt|pie|journey|mindmap|gitGraph)\b/i.test(header ?? "")) {
    return null;
  } else {
    statements = lines;
    dir = "TD";
  }
  statements = statements
    .flatMap(line => line.split(/;(?=(?:[^\[\]{}()]|\[[^\]]*\]|\{[^}]*\}|\([^)]*\))*$)/))
    .map(line => line.trim())
    .filter(line => line && !FLOW_IGNORED_LINE.test(line));
  if (!statements.some(line => /--?>|-\.->|==>|---/.test(line))) return null;
  return renderFlowchart(statements, dir.toUpperCase() === "LR" || dir.toUpperCase() === "RL");
}

const FLOW_NODE = /^([\w.-]+?)(?:\(\[([^\]]*)\]\)|\(\(([^)]*)\)\)|\[\(([^)]*)\)\]|\[\[([^\]]*)\]\]|\{\{([^}]*)\}\}|\[([^\]]*)\]|\(([^)]*)\)|\{([^}]*)\}|>([^\]]*)\]|(?=\s|-->|-\.->|==>|---|--(?:\s|$)|-\.(?:\s|$)|==(?:\s|$)|:::|$))(?::::[\w-]+)?/;
const FLOW_EDGE = /^\s*(?:(-->|-\.->|==>|---)\s*(?:\|([^|]*)\|\s*)?|--\s+([^-\n]+?)\s+-->\s*|-\.\s+([^.\n]+?)\s+\.->\s*|==\s+([^=\n]+?)\s+==>\s*)/;
const NODE_WIDTH = 144;
const NODE_HEIGHT = 48;

function renderFlowchart(lines, horizontal) {
  const nodes = new Map();
  const edges = [];
  for (const line of lines) {
    let rest = line;
    let incoming;
    while (rest) {
      const match = FLOW_NODE.exec(rest);
      if (!match) return null;
      const [, id, stadium, circle, db, sub, hex, box, round, diamond, flag] = match;
      const label = stadium ?? circle ?? db ?? sub ?? hex ?? box ?? round ?? diamond ?? flag;
      const isDiamond = diamond !== undefined || hex !== undefined;
      const isRound = stadium !== undefined || circle !== undefined || round !== undefined;
      if (!nodes.has(id) || label !== undefined) {
        nodes.set(id, { id, label: (label ?? id).trim().replace(/^"(.*)"$/, "$1"),
          shape: isDiamond ? "diamond" : isRound ? "round" : "box" });
      }
      if (incoming) edges.push({ ...incoming, to: id });
      rest = rest.slice(match[0].length).trim();
      if (!rest) break;
      const edge = FLOW_EDGE.exec(rest);
      if (!edge) return null;
      const arrow = edge[1] || (edge[4] ? "-.->" : "-->");
      const edgeLabel = (edge[2] ?? edge[3] ?? edge[4] ?? edge[5])?.trim();
      incoming = { from: id, dashed: arrow === "-.->", label: edgeLabel };
      rest = rest.slice(edge[0].length).trim();
      if (!rest || edges.length > 100) return null;
    }
  }
  if (!nodes.size || nodes.size > 40) return null;

  // Assign depths in dependency order. If a cycle blocks progress, start its
  // first node on the next available layer and draw the back edge accordingly.
  const remaining = new Set(nodes.keys());
  const depth = new Map();
  const groups = [];
  while (remaining.size) {
    const ready = [...remaining].filter(id => edges.every(edge =>
      edge.to !== id || edge.from === id || !remaining.has(edge.from)));
    for (const id of ready.length ? ready : [[...remaining][0]]) {
      const layer = Math.max(0, ...edges.filter(edge => edge.to === id && depth.has(edge.from))
        .map(edge => depth.get(edge.from) + 1));
      depth.set(id, layer);
      (groups[layer] ??= []).push(nodes.get(id));
      remaining.delete(id);
    }
  }

  const across = Math.max(...groups.map(group => group.length));
  const columns = horizontal ? groups.length : across;
  const rows = horizontal ? across : groups.length;
  const stepX = horizontal ? 234 : 176;
  const stepY = horizontal ? 78 : 110;
  const width = (columns - 1) * stepX + NODE_WIDTH + 48;
  const height = (rows - 1) * stepY + NODE_HEIGHT + 72;
  const svg = diagramSvg(width, height);
  groups.forEach((group, layer) => group.forEach((node, position) => {
    const centered = position + (across - group.length) / 2;
    node.x = 24 + NODE_WIDTH / 2 + (horizontal ? layer : centered) * stepX;
    node.y = 36 + NODE_HEIGHT / 2 + (horizontal ? centered : layer) * stepY;
  }));
  for (const edge of edges) {
    const from = nodes.get(edge.from);
    const to = nodes.get(edge.to);
    if (from === to) {
      const { x, y } = from;
      const top = y - NODE_HEIGHT / 2;
      svg.append(svgElement("path", { d: `M${x - 24} ${top} C${x - 24} ${top - 28} ${x + 24} ${top - 28} ${x + 24} ${top}`,
        class: "mermaid-edge", "marker-end": svg.arrow, "stroke-dasharray": edge.dashed ? "5 4" : "none" }));
      if (edge.label) svg.append(diagramText(x, top - 26, edge.label, "mermaid-edge-label"));
      continue;
    }
    const direction = Math.sign(horizontal ? to.x - from.x : to.y - from.y) || 1;
    const dx = horizontal ? direction * NODE_WIDTH / 2 : 0;
    const dy = horizontal ? 0 : direction * NODE_HEIGHT / 2;
    svg.append(diagramLine(from.x + dx, from.y + dy, to.x - dx, to.y - dy, svg.arrow, edge.dashed));
    if (edge.label) svg.append(diagramText((from.x + to.x) / 2, (from.y + to.y) / 2 - 8, edge.label, "mermaid-edge-label"));
  }
  for (const { x, y, shape, label } of nodes.values()) {
    if (shape === "diamond") {
      svg.append(svgElement("polygon", { points: `${x},${y - 24} ${x + 72},${y} ${x},${y + 24} ${x - 72},${y}`, class: "mermaid-node" }));
    } else {
      svg.append(svgElement("rect", { x: x - 72, y: y - 24, width: NODE_WIDTH, height: NODE_HEIGHT,
        rx: shape === "round" ? 22 : 6, class: "mermaid-node" }));
    }
    svg.append(diagramText(x, y, label, "", shape === "diamond" ? 105 : 124));
  }
  return svg;
}

function renderSequence(lines) {
  const participants = new Map();
  const messages = [];
  for (const line of lines) {
    const actor = /^(?:participant|actor)\s+(\w+)(?:\s+as\s+(.+))?$/.exec(line);
    if (actor) {
      participants.set(actor[1], actor[2] || actor[1]);
      continue;
    }
    const message = /^(\w+)\s*(--?>>?)\s*(\w+)\s*:\s*(.+)$/.exec(line);
    if (!message) return null;
    const [, from, arrow, to, text] = message;
    for (const id of [from, to]) if (!participants.has(id)) participants.set(id, id);
    messages.push({ from, to, text, dashed: arrow.startsWith("--") });
  }
  if (!participants.size || participants.size > 16 || messages.length > 80) return null;
  const step = 174;
  const height = 86 + messages.length * 50;
  const svg = diagramSvg(step * participants.size + 32, height);
  const positions = new Map();
  let x = 90;
  for (const [id, label] of participants) {
    positions.set(id, x);
    svg.append(svgElement("rect", { x: x - 66, y: 12, width: 132, height: 32, rx: 6, class: "mermaid-node" }),
      diagramText(x, 28, label, "", 116), diagramLine(x, 44, x, height - 14, null, true));
    x += step;
  }
  messages.forEach(({ from, to, text, dashed }, index) => {
    const start = positions.get(from);
    const end = positions.get(to);
    const y = 78 + index * 50;
    if (start === end) {
      svg.append(svgElement("path", { d: `M${start} ${y} h32 v16 h-32`, class: "mermaid-edge",
        "marker-end": svg.arrow, "stroke-dasharray": dashed ? "5 4" : "none" }));
    } else {
      svg.append(diagramLine(start, y, end, y, svg.arrow, dashed));
    }
    svg.append(diagramText(start === end ? start + 30 : (start + end) / 2, y - 12, text, "mermaid-edge-label", Math.abs(start - end) || 125));
  });
  return svg;
}

let nextDiagram = 0;
function diagramSvg(width, height) {
  const svg = svgElement("svg", { viewBox: `0 0 ${width} ${height}`, width, height, class: "mermaid-diagram" });
  const id = `canvas-mermaid-arrow-${++nextDiagram}`;
  const defs = svgElement("defs");
  const marker = svgElement("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" });
  marker.append(svgElement("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "mermaid-arrow" }));
  defs.append(marker);
  svg.append(defs);
  svg.arrow = `url(#${id})`;
  return svg;
}

function diagramLine(x1, y1, x2, y2, arrow, dashed) {
  return svgElement("line", { x1, y1, x2, y2, class: "mermaid-edge",
    "stroke-dasharray": dashed ? "5 4" : "none", ...(arrow ? { "marker-end": arrow } : {}) });
}

function diagramText(x, y, label, className, maxWidth = 140) {
  const attrs = { x, y, class: className, "text-anchor": "middle", "dominant-baseline": "central" };
  if ([...label].length * 7 > maxWidth) Object.assign(attrs, { textLength: maxWidth, lengthAdjust: "spacingAndGlyphs" });
  return svgElement("text", attrs, label);
}
