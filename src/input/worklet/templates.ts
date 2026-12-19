/**
 * Per-key spectral templates from calibration (PLAN.md §2).
 * The detection algorithm itself is decided by Phase 0 (research/); these are
 * the allocation-free primitives the worklet will use.
 */
import type { MidiNote } from '../../music/notes';

/** Serializable template set, as stored in IndexedDB and sent to the worklet. */
export interface TemplateSet {
  sampleRate: number;
  fftSize: number;
  /** One L2-normalised magnitude spectrum (length fftSize/2+1) per calibrated key. */
  templates: { note: MidiNote; spectrum: Float32Array }[];
  createdAt: number;
}

/** Normalise a vector to unit L2 length in place. Returns the original norm. */
export function normalizeL2(v: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i]! * v[i]!;
  const norm = Math.sqrt(sum);
  if (norm > 0) for (let i = 0; i < v.length; i++) v[i] = v[i]! / norm;
  return norm;
}

/** Cosine similarity of `frame` (any scale) with a unit-normalised `template`. */
export function cosineToTemplate(frame: Float32Array, template: Float32Array): number {
  let dot = 0;
  let ff = 0;
  const n = Math.min(frame.length, template.length);
  for (let i = 0; i < n; i++) {
    const f = frame[i]!;
    dot += f * template[i]!;
    ff += f * f;
  }
  return ff > 0 ? dot / Math.sqrt(ff) : 0;
}
