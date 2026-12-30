// @ts-check
/**
 * Measure speech-end -> first audible browser playback on one browser clock
 * via performance.now(). A short response can finish generating while its
 * first samples are still buffered, so response.done doesn't end the wait.
 */
export class PlaybackLatency {
  /** @param {{ now?: () => number }} [options] */
  constructor({ now = () => performance.now() } = {}) {
    this._now = now;
    this.reset();
  }

  reset() {
    this.source = "";
    this.endedAt = 0;
    this.responseId = "";
  }

  /** @param {"local"|"server"} source */
  speechEnded(source) {
    this.reset();
    this.endedAt = this._now();
    this.source = source;
  }

  /** @param {string} responseId */
  responseStarted(responseId) {
    if (this.source) this.responseId = responseId;
  }

  audible() {
    if (!this.responseId) return null;
    const result = {
      elapsedMs: this._now() - this.endedAt,
      source: this.source,
      responseId: this.responseId,
    };
    this.reset();
    return result;
  }
}
