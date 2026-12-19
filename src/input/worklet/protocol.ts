/** Messages between AudioNoteInput (main thread) and the detector worklet. Types only. */
import type { MidiNote } from '../../music/notes';
import type { NoteEvent } from '../NoteInput';
import type { TemplateSet } from './templates';

export const DETECTOR_PROCESSOR_NAME = 'note-detector';

export type ToWorklet =
  | { type: 'expected'; notes: MidiNote[] | null }
  | { type: 'templates'; set: TemplateSet | null };

export type FromWorklet =
  | { type: 'level'; rms: number; peak: number; clipped: boolean; time: number }
  | { type: 'onset'; time: number; flux: number }
  | { type: 'note'; event: NoteEvent };
