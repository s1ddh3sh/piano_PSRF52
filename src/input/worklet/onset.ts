/**
 * Spectral-flux onset detector with an adaptive threshold (PLAN.md §2, stage 1).
 * Allocation-free after construction.
 */
export interface OnsetOptions {
  /** Number of past flux values used for the adaptive threshold. */
  historyLength: number;
  /** Threshold = mean(history) * multiplier + delta. */
  multiplier: number;
  delta: number;
  /** Minimum frames between two onsets. */
  minIntervalFrames: number;
}

export const DEFAULT_ONSET_OPTIONS: OnsetOptions = {
  historyLength: 16,
  multiplier: 1.8,
  delta: 0.5,
  minIntervalFrames: 8,
};

export class OnsetDetector {
  private readonly prev: Float32Array;
  private readonly history: Float32Array;
  private historyPos = 0;
  private framesSinceOnset = Number.MAX_SAFE_INTEGER;
  /** Last computed flux, for debugging/visualisation. */
  lastFlux = 0;

  constructor(
    bins: number,
    private readonly opts: OnsetOptions = DEFAULT_ONSET_OPTIONS,
  ) {
    this.prev = new Float32Array(bins);
    this.history = new Float32Array(opts.historyLength);
  }

  /** Feed one magnitude frame. Returns true if this frame is an onset. */
  process(mag: Float32Array): boolean {
    let flux = 0;
    const n = this.prev.length;
    for (let k = 0; k < n; k++) {
      // Log compression makes flux less dominated by loud low partials.
      const v = Math.log1p(mag[k]!);
      const d = v - this.prev[k]!;
      if (d > 0) flux += d;
      this.prev[k] = v;
    }
    this.lastFlux = flux;

    let mean = 0;
    for (let i = 0; i < this.history.length; i++) mean += this.history[i]!;
    mean /= this.history.length;
    this.history[this.historyPos] = flux;
    this.historyPos = (this.historyPos + 1) % this.history.length;

    this.framesSinceOnset++;
    const threshold = mean * this.opts.multiplier + this.opts.delta;
    if (flux > threshold && this.framesSinceOnset >= this.opts.minIntervalFrames) {
      this.framesSinceOnset = 0;
      return true;
    }
    return false;
  }

  reset(): void {
    this.prev.fill(0);
    this.history.fill(0);
    this.framesSinceOnset = Number.MAX_SAFE_INTEGER;
  }
}
