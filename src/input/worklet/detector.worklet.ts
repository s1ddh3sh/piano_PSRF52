/// <reference path="./worklet-env.d.ts" />
/**
 * Detector AudioWorklet: ring buffer → FFT → onset → (pitch) → NoteEvent.
 *
 * Rules (CLAUDE.md): no allocation inside process() except the postMessage
 * payloads, which are rate-limited (level at ~30 Hz) or event-driven (onsets/notes).
 *
 * Pitch confirmation (stage 2) is intentionally not implemented yet: the
 * algorithm is chosen in Phase 0 from research/ results. See PLAN.md §2 and §6.
 */
import { Spectrum } from './spectrum';
import { OnsetDetector } from './onset';
import { DETECTOR_PROCESSOR_NAME, type FromWorklet, type ToWorklet } from './protocol';
import type { TemplateSet } from './templates';
import type { MidiNote } from '../../music/notes';

const RING_SIZE = 8192; // > largest analysis window
const ONSET_FFT = 1024; // ~21 ms @ 48 kHz
const ONSET_HOP = 256; // ~5.3 ms @ 48 kHz
const LEVEL_INTERVAL_SEC = 1 / 30;
const CLIP_THRESHOLD = 0.98;

class DetectorProcessor extends AudioWorkletProcessor {
  private readonly ring = new Float32Array(RING_SIZE);
  private writeIndex = 0;
  private samplesSinceHop = 0;

  private readonly onsetFft = new Spectrum(ONSET_FFT);
  private readonly onsetMag = new Float32Array(ONSET_FFT / 2 + 1);
  private readonly onset = new OnsetDetector(ONSET_FFT / 2 + 1);

  private levelSumSq = 0;
  private levelPeak = 0;
  private levelCount = 0;
  private levelClipped = false;
  private readonly levelInterval = Math.round(sampleRate * LEVEL_INTERVAL_SEC);

  // Score-informed hint and calibration data, used by stage 2 (Phase 1/3).
  private expected: MidiNote[] | null = null;
  private templates: TemplateSet | null = null;

  constructor() {
    super();
    this.port.onmessage = (e: MessageEvent<ToWorklet>) => {
      const msg = e.data;
      if (msg.type === 'expected') this.expected = msg.notes;
      else if (msg.type === 'templates') this.templates = msg.set;
    };
  }

  process(inputs: Float32Array[][]): boolean {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const left = input[0]!;
    const right = input[1];
    const n = left.length;

    for (let i = 0; i < n; i++) {
      // Downmix to mono: the PSR-F52 output is stereo but the content is centred.
      const s = right ? 0.5 * (left[i]! + right[i]!) : left[i]!;
      this.ring[this.writeIndex] = s;
      this.writeIndex = (this.writeIndex + 1) % RING_SIZE;

      const a = Math.abs(s);
      this.levelSumSq += s * s;
      if (a > this.levelPeak) this.levelPeak = a;
      if (a >= CLIP_THRESHOLD) this.levelClipped = true;
      this.levelCount++;

      if (++this.samplesSinceHop >= ONSET_HOP) {
        this.samplesSinceHop = 0;
        this.analyzeHop(currentTime + (i + 1) / sampleRate);
      }

      if (this.levelCount >= this.levelInterval) this.flushLevel(currentTime + (i + 1) / sampleRate);
    }
    return true;
  }

  private analyzeHop(time: number): void {
    this.onsetFft.magnitude(this.ring, this.writeIndex, this.onsetMag);
    if (this.onset.process(this.onsetMag)) {
      // Report the onset at the centre of the analysis window.
      const t = time - ONSET_FFT / 2 / sampleRate;
      this.post({ type: 'onset', time: t, flux: this.onset.lastFlux });
      // TODO(Phase 1): stage-2 pitch confirmation using this.templates and
      // this.expected over a note-dependent window, then post { type: 'note' }.
      void this.expected;
      void this.templates;
    }
  }

  private flushLevel(time: number): void {
    const rms = Math.sqrt(this.levelSumSq / this.levelCount);
    this.post({ type: 'level', rms, peak: this.levelPeak, clipped: this.levelClipped, time });
    this.levelSumSq = 0;
    this.levelPeak = 0;
    this.levelCount = 0;
    this.levelClipped = false;
  }

  private post(msg: FromWorklet): void {
    this.port.postMessage(msg);
  }
}

registerProcessor(DETECTOR_PROCESSOR_NAME, DetectorProcessor);
