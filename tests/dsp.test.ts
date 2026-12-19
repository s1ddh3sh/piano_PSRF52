import { describe, expect, it } from 'vitest';
import { Spectrum } from '../src/input/worklet/spectrum';
import { OnsetDetector } from '../src/input/worklet/onset';
import { cosineToTemplate, normalizeL2 } from '../src/input/worklet/templates';

const SR = 48000;

function sine(freq: number, n: number, amp = 0.5): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = amp * Math.sin((2 * Math.PI * freq * i) / SR);
  return out;
}

function peakBin(mag: Float32Array): number {
  let best = 0;
  for (let k = 1; k < mag.length; k++) if (mag[k]! > mag[best]!) best = k;
  return best;
}

describe('Spectrum', () => {
  it('finds the peak of a sine at the right bin', () => {
    const fft = new Spectrum(4096);
    const mag = new Float32Array(fft.bins);
    const ring = sine(440, 8192);
    fft.magnitude(ring, 0, mag); // last 4096 samples, wrapped read
    const binHz = SR / fft.size;
    expect(Math.abs(fft.binFreq(peakBin(mag), SR) - 440)).toBeLessThanOrEqual(binHz);
  });

  it('rejects non power-of-two sizes', () => {
    expect(() => new Spectrum(1000)).toThrow();
  });
});

describe('OnsetDetector', () => {
  it('fires once when a tone starts after silence', () => {
    const size = 1024;
    const hop = 256;
    const fft = new Spectrum(size);
    const mag = new Float32Array(fft.bins);
    const det = new OnsetDetector(fft.bins);

    const signal = new Float32Array(SR / 2); // 0.5 s: silence then A4 at 0.25 s
    signal.set(sine(440, SR / 4), SR / 4);

    const onsets: number[] = [];
    for (let end = size; end <= signal.length; end += hop) {
      const frame = signal.subarray(end - size, end);
      fft.magnitude(frame, 0, mag);
      if (det.process(mag)) onsets.push(end / SR);
    }
    expect(onsets).toHaveLength(1);
    expect(onsets[0]!).toBeGreaterThanOrEqual(0.25);
    expect(onsets[0]!).toBeLessThan(0.25 + size / SR + hop / SR);
  });
});

describe('templates', () => {
  it('matches a frame to the template of the same note best', () => {
    const fft = new Spectrum(4096);
    const spec = (f: number) => {
      const m = new Float32Array(fft.bins);
      fft.magnitude(sine(f, 4096), 0, m);
      return m;
    };
    const tA = spec(440);
    const tC = spec(261.63);
    normalizeL2(tA);
    normalizeL2(tC);
    const frame = spec(440);
    expect(cosineToTemplate(frame, tA)).toBeGreaterThan(0.99);
    expect(cosineToTemplate(frame, tC)).toBeLessThan(0.1);
  });
});
