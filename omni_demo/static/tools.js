// @ts-check
/**
 * Standalone Omni tool catalog and deduplicating tool executor.
 * Note: camera_snapshot is intentionally omitted — Omni uses native 1fps live video.
 */

/** @type {Record<string, { type: "function", name: string, description: string, parameters: object }>} */
export const TOOL_DEFS = {
  web_search: {
    type: "function",
    name: "web_search",
    description:
      "Search the web for current or factual information you don't already know " +
      "(news, prices, facts, documentation). Returns the top results with titles, " +
      "snippets and URLs.",
    parameters: {
      type: "object",
      properties: { query: { type: "string", description: "The search query." } },
      required: ["query"],
    },
  },
  canvas_add_card: {
    type: "function",
    name: "canvas_add_card",
    description:
      "Add a fact, decision, action item, diagram, or note to the Canvas. " +
      "Returns the card ID for later edits.",
    parameters: {
      type: "object",
      properties: {
        kind: { type: "string", enum: ["fact", "decision", "action_item", "diagram", "note"] },
        title: { type: "string" },
        body: { type: "string" },
        diagram_type: { type: "string", enum: ["mermaid", "svg"] },
        diagram_code: { type: "string", description: "Simple Mermaid flowchart or sequence diagram, or inline SVG." },
        speaker: { type: "string" },
        timestamp_ms: { type: "number", description: "Milliseconds from the start of the conversation." },
        tags: { type: "array", items: { type: "string" } },
        card_id: { type: "string" },
      },
      required: ["kind", "title"],
      additionalProperties: false,
    },
  },
  canvas_update_card: {
    type: "function",
    name: "canvas_update_card",
    description: "Update the supplied fields of a Canvas card.",
    parameters: {
      type: "object",
      properties: {
        card_id: { type: "string" },
        title: { type: "string" },
        body: { type: "string" },
        diagram_type: { type: "string", enum: ["mermaid", "svg"] },
        diagram_code: { type: "string" },
        status: { type: "string" },
        tags: { type: "array", items: { type: "string" } },
      },
      required: ["card_id"],
      additionalProperties: false,
    },
  },
  canvas_remove_card: {
    type: "function",
    name: "canvas_remove_card",
    description: "Remove a Canvas card by its ID.",
    parameters: {
      type: "object",
      properties: { card_id: { type: "string" } },
      required: ["card_id"],
      additionalProperties: false,
    },
  },
};

/**
 * Build the active tool definitions sent in `session.update`.
 * Advertises `web_search` only when `/config` says `searchEnabled: true`
 * and the user toggle is enabled. Never declares `camera_snapshot`.
 *
 * @param {{ searchEnabled: boolean, webSearchEnabled?: boolean }} options
 */
export function getActiveToolDefs({ searchEnabled, webSearchEnabled = true }) {
  const defs = [];
  if (searchEnabled === true && webSearchEnabled !== false) {
    defs.push(TOOL_DEFS.web_search);
  }
  defs.push(
    TOOL_DEFS.canvas_add_card,
    TOOL_DEFS.canvas_update_card,
    TOOL_DEFS.canvas_remove_card,
  );
  return defs;
}

/**
 * Execute a web search via the same-origin `POST /search` endpoint.
 * @param {string} query
 * @param {{ fetchImpl?: typeof fetch, searchUrl?: string }} [options]
 * @returns {Promise<string>}
 */
export async function execWebSearch(query, { fetchImpl = globalThis.fetch, searchUrl = "/search" } = {}) {
  if (!query || !query.trim()) {
    return JSON.stringify({ error: "No query provided." });
  }
  const res = await fetchImpl(searchUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: query.trim() }),
  });
  if (!res.ok) {
    let detail = String(res.status);
    try {
      const errJson = await res.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch { /* ignore */ }
    throw new Error(`search error (${detail})`);
  }
  const json = await res.json();
  if (typeof json === "string") return json;
  const today = new Date().toISOString().slice(0, 10);
  const results = Array.isArray(json?.results) ? json.results : [];
  const summary = {
    date: today,
    ...(json?.answer ? { answer: json.answer } : {}),
    results: results.map((r) => ({
      title: r.title ?? "",
      snippet: r.snippet ?? "",
      url: r.url ?? "",
    })),
  };
  return JSON.stringify(summary);
}

/**
 * Extract a function call from either `response.output_item.done` or
 * `response.function_call_arguments.done`.
 * @param {any} event
 * @returns {{ callId: string, name: string, arguments: string } | null}
 */
export function extractToolCall(event) {
  if (!event || typeof event !== "object") return null;
  if (event.type === "response.output_item.done" && event.item?.type === "function_call") {
    const item = event.item;
    return {
      callId: typeof item.call_id === "string" ? item.call_id : "",
      name: typeof item.name === "string" ? item.name : "",
      arguments: typeof item.arguments === "string"
        ? item.arguments
        : JSON.stringify(item.arguments ?? {}),
    };
  }
  if (event.type === "response.function_call_arguments.done") {
    return {
      callId: typeof event.call_id === "string" ? event.call_id : "",
      name: typeof event.name === "string" ? event.name : "",
      arguments: typeof event.arguments === "string"
        ? event.arguments
        : JSON.stringify(event.arguments ?? {}),
    };
  }
  return null;
}

export class ToolExecutor {
  /**
   * @param {{
   *   canvas: { addCard: Function, updateCard: Function, removeCard: Function },
   *   isSearchEnabled?: () => boolean,
   *   searchFn?: (query: string) => Promise<string>,
   * }} options
   */
  constructor({ canvas, isSearchEnabled = () => true, searchFn = (q) => execWebSearch(q) }) {
    this.canvas = canvas;
    this.isSearchEnabled = isSearchEnabled;
    this.searchFn = searchFn;
    /** @type {Set<string>} */
    this.executedCallIds = new Set();
  }

  reset() {
    this.executedCallIds.clear();
  }

  /**
   * Deduplicate by `call_id` and execute the tool at most once.
   * @param {any} event
   * @returns {Promise<{ callId: string, name: string, arguments: string, output: string, duplicate: boolean } | null>}
   */
  async handleServerEvent(event) {
    const call = extractToolCall(event);
    if (!call) return null;
    if (call.callId) {
      if (this.executedCallIds.has(call.callId)) {
        return { ...call, output: "", duplicate: true };
      }
      this.executedCallIds.add(call.callId);
    }

    let args = /** @type {Record<string, any>} */ ({});
    try {
      args = JSON.parse(call.arguments || "{}");
    } catch {
      args = {};
    }

    let output;
    try {
      if (call.name === "web_search") {
        if (!this.isSearchEnabled()) {
          output = JSON.stringify({ error: "Web search is disabled." });
        } else {
          const query = typeof args.query === "string" ? args.query : "";
          output = await this.searchFn(query);
        }
      } else if (call.name === "canvas_add_card") {
        output = JSON.stringify(this.canvas.addCard(args, call.callId));
      } else if (call.name === "canvas_update_card") {
        output = JSON.stringify(this.canvas.updateCard(args, call.callId));
      } else if (call.name === "canvas_remove_card") {
        output = JSON.stringify(this.canvas.removeCard(args, call.callId));
      } else {
        output = JSON.stringify({ error: `Unknown tool: ${call.name}` });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      output = JSON.stringify({ error: `Tool failed: ${msg}` });
    }

    return { ...call, output, duplicate: false };
  }
}
