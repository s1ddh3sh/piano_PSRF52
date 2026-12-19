/**
 * The stable boundary between note sources (audio, MIDI) and everything above.
 * Nothing outside src/input may care which implementation is in use.
 * Keep this interface stable (see PLAN.md §5).
 */
import type { MidiNote } from '../music/notes';

export type { MidiNote };

export interface NoteEvent {
  type: 'on' | 'off';
  note: MidiNote;
  /** AudioContext time, seconds. */
  time: number;
  /** 0..1 (always 1 for MIDI). */
  confidence: number;
}

export interface NoteInput {
  start(): Promise<void>;
  stop(): void;
  /** Subscribe to note events. Returns an unsubscribe function. */
  onEvent(cb: (e: NoteEvent) => void): () => void;
  /** Optional hint for score-informed detection. Audio input uses it; MIDI ignores it. */
  setExpected?(notes: MidiNote[] | null): void;
  /** Seconds. */
  readonly latencyEstimate: number;
}

/** Small helper shared by NoteInput implementations. */
export class NoteEventEmitter {
  private readonly listeners = new Set<(e: NoteEvent) => void>();

  on(cb: (e: NoteEvent) => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  emit(e: NoteEvent): void {
    for (const cb of this.listeners) cb(e);
  }
}
