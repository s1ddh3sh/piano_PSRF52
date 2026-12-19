/**
 * Allocation-free real FFT magnitude spectrum (radix-2, in-place).
 * All buffers are allocated in the constructor; `magnitude()` allocates nothing,
 * so it is safe inside AudioWorkletProcessor.process().
 */
export class Spectrum {
  readonly size: number;
  readonly bins: number;
  private readonly re: Float32Array;
  private readonly im: Float32Array;
  private readonly window: Float32Array;
  private readonly cos: Float32Array;
  private readonly sin: Float32Array;
  private readonly rev: Uint32Array;

  constructor(size: number) {
    if (size < 2 || (size & (size - 1)) !== 0) throw new Error(`FFT size must be a power of 2, got ${size}`);
    this.size = size;
    this.bins = size / 2 + 1;
    this.re = new Float32Array(size);
    this.im = new Float32Array(size);
    this.window = new Float32Array(size);
    this.cos = new Float32Array(size / 2);
    this.sin = new Float32Array(size / 2);
    this.rev = new Uint32Array(size);

    for (let i = 0; i < size; i++) this.window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (size - 1)); // Hann
    for (let i = 0; i < size / 2; i++) {
      this.cos[i] = Math.cos((-2 * Math.PI * i) / size);
      this.sin[i] = Math.sin((-2 * Math.PI * i) / size);
    }
    const bits = Math.log2(size);
    for (let i = 0; i < size; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
  }

  /**
   * Windowed magnitude spectrum of the last `size` samples of a ring buffer.
   * @param ring circular sample buffer (length >= size)
   * @param writeIndex index of the next write in `ring` (i.e. one past the newest sample)
   * @param out length >= bins; receives |X[k]| for k = 0..size/2
   */
  magnitude(ring: Float32Array, writeIndex: number, out: Float32Array): void {
    const n = this.size;
    const len = ring.length;
    const start = writeIndex - n + len * 2; // keep positive before modulo
    for (let i = 0; i < n; i++) {
      const s = ring[(start + i) % len]! * this.window[i]!;
      const j = this.rev[i]!;
      this.re[j] = s;
      this.im[j] = 0;
    }
    this.fftInPlace();
    for (let k = 0; k < this.bins; k++) {
      const r = this.re[k]!;
      const m = this.im[k]!;
      out[k] = Math.sqrt(r * r + m * m);
    }
  }

  /** Centre frequency of bin k in Hz. */
  binFreq(k: number, sampleRate: number): number {
    return (k * sampleRate) / this.size;
  }

  private fftInPlace(): void {
    const n = this.size;
    const re = this.re;
    const im = this.im;
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const step = n / len;
      for (let i = 0; i < n; i += len) {
        for (let j = 0; j < half; j++) {
          const wr = this.cos[j * step]!;
          const wi = this.sin[j * step]!;
          const a = i + j;
          const b = a + half;
          const xr = re[b]! * wr - im[b]! * wi;
          const xi = re[b]! * wi + im[b]! * wr;
          re[b] = re[a]! - xr;
          im[b] = im[a]! - xi;
          re[a] = re[a]! + xr;
          im[a] = im[a]! + xi;
        }
      }
    }
  }
}
