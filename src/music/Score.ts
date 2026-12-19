import type { MidiNote } from './notes';

export type Finger = 1 | 2 | 3 | 4 | 5;
export type Hand = 'L' | 'R';

export interface ScoreEvent {
  id: string;
  /** Chord = several notes. */
  notes: MidiNote[];
  /** Beats from the start of the score. */
  start: number;
  /** Beats. */
  duration: number;
  hand: Hand;
  finger?: Finger[];
  measure: number;
}

export interface Score {
  title: string;
  /** BPM. */
  tempo: number;
  timeSignature: [number, number];
  events: ScoreEvent[];
}

/** Convert a beat position to seconds at the score's tempo, scaled by a tempo factor (0.5 = half speed). */
export function beatsToSeconds(beats: number, tempo: number, tempoFactor = 1): number {
  return (beats * 60) / (tempo * tempoFactor);
}
