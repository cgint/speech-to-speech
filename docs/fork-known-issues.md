# Fork Known Issues & Deferred Findings

Recorded during the multi-angle cross-check of fork `main` (`bfd02182`, 2026-12-30) after integrating upstream `origin/main` (`b36689b4`), standalone `omni_demo/`, and `feat/meeting-diarization-canvas` (`abc69587`).

None of these items are merge regressions; they are inherited feature-branch behaviors, pre-existing upstream issues, or CI/packaging gaps tracked here for follow-up.

---

## Demo & Meeting Canvas (inherited from `abc69587`)

1. **Canvas tools are unconditionally registered on every `demo/` session**
   - **Location:** `demo/main.js:428-434` (`activeToolDefs()`), `demo/index.html:429-470` (`#tools-modal`)
   - **Detail:** `canvas_add_card`, `canvas_update_card`, and `canvas_remove_card` are always pushed into every session's tool list, while `#tools-modal` only exposes toggles for `Web search` and `Camera`.
   - **Impact:** Users cannot disable all tools to get a tool-free session (`tools: []`, `tool_choice: "none"`), and if the model invokes `canvas_add_card` during a normal 1-on-1 chat, `syncCanvasStage()` (`demo/main.js:484-496`) collapses the central voice orb into a 58px top-bar pill.

2. **`test:agents:adapter` in `demo/package.json` requires Playwright/Chromium**
   - **Location:** `demo/package.json:6`, `demo/tests/speaker-lanes-canvas.test.mjs:4`, `demo/README.md:107-109`
   - **Detail:** `tests/speaker-lanes-canvas.test.mjs` imports `@playwright/test` and launches Chromium 3 times, unlike the other 11 pure Node tests in `test:agents:adapter`.
   - **Impact:** Local runs without Playwright browsers fail, contradicting `demo/README.md` (which documents `test:agents:adapter` as the non-browser check). CI passes only because `.github/workflows/ci.yml:84-85` installs Chromium beforehand.

3. **Minor `demo/` UI and cache-busting notes**
   - **Drawer chrome always visible:** Opening Conversation History always shows `Listen Only (Meeting)`, `Ask Now`, and `History | Lanes | Canvas` tabs (`demo/index.html:201-212`), and ordinary transcripts increment the `Lanes` tab badge (`demo/main.js:1723-1734`) even when diarization is off.
   - **Unbumped cache-buster query strings:** `demo/main.js:20,23` still imports `./s2s-realtime-client.js?v=language-fallback-20261208` and `./ui/chat.js?v=language-fallback-20261208` despite modifications in `bfd02182` (potential stale browser cache on deployed Spaces).
   - **Short-viewport stage gap (unverified visually):** Wrapping the orb and controls inside `#speech-dock` (`gap: 20px`) and `.speech-dock-meta` (`gap: 12px`) (`demo/style.css:2818-2831`) bypasses the existing `@media (max-height: 780px)` / `@media (max-height: 560px)` `.stage` gap tightening (`demo/style.css:2698,2710`).

4. **Stray root brainstorm note**
   - **Location:** `ASSISTANT_NAME_STATUS.md`
   - **Detail:** 5-line personal brainstorm note on assistant name candidates committed at repo root and unreferenced anywhere in the repo.

---

## Realtime Conversation History (pre-existing upstream `b36689b4`)

5. **Dismissed nonempty foreground transcript skipped by `previous_item_id` after deleting resumed assistant reply**
   - **Location:** `src/speech_to_speech/api/openai_realtime/handlers/audio.py:324-335`, `src/speech_to_speech/api/openai_realtime/handlers/conversation.py:405-417`
   - **Detail:** A dismissed, nonempty foreground transcript remains retrievable, but deleting the resumed assistant reply causes the next `previous_item_id` to skip it (reproduced in memory on both `bfd02182` and upstream `b36689b4`).

---

## Standalone Omni Prototype (`omni_demo/`) & CI Coverage

6. **`omni_demo/` is not wired into root CI**
   - **Location:** `.github/workflows/ci.yml`
   - **Detail:** Root CI runs `ruff`, `mypy`, `pytest tests/`, and `demo` npm scripts, but does not run `omni_demo/` unit tests or `ruff check`.

7. **Live Omni tests and Playwright browser suites not yet exercised on integrated `main`**
   - **Detail:** The 3 `@pytest.mark.live` tests in `omni_demo/tests/` require a live Omni backend, and Playwright browser suites (`demo` `test:ui`, `test:agents:ws`, `test:agents:webrtc`, `speaker-lanes-canvas.test.mjs`, `omni_demo/tests/browser.test.mjs`, `omni_demo/tests/comparison.mjs`) were excluded from the read-only/offline cross-check.
