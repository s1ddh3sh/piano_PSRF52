import type { MidiNote } from '../music/notes';
import type { Judgement } from './LessonEngine';

/** Seconds. Initial values from PLAN.md §5; tune in Phase 3. */
export interface TimingWindows {
  perfect: number;
  good: number;
  /** Beyond this the played note no longer counts for the expected event. */
  max: number;
}

export const DEFAULT_WINDOWS: TimingWindows = {
  perfect: 0.05,
  good: 0.12,
  max: 0.3,
};

/**
 * Judge one played note against one expected event.
 * @param offset playedTime - expectedTime, seconds (negative = early)
 * @param expected the notes of the expected event
 */
export function judge(
  note: MidiNote,
  offset: number,
  expected: readonly MidiNote[],
  windows: TimingWindows = DEFAULT_WINDOWS,
): Judgement {
  if (!expected.includes(note)) return 'wrong';
  const a = Math.abs(offset);
  if (a <= windows.perfect) return 'perfect';
  if (a <= windows.good) return 'good';
  if (a > windows.max) return 'missed';
  return offset < 0 ? 'early' : 'late';
}
