/** MIDI note number. 36..96 for the PSR-F52 (C2..C7). */
export type MidiNote = number;

/** PSR-F52 range: 61 keys, C2..C7 in scientific pitch. */
export const KEYBOARD_LOW: MidiNote = 36;
export const KEYBOARD_HIGH: MidiNote = 96;
export const KEYBOARD_KEYS = KEYBOARD_HIGH - KEYBOARD_LOW + 1; // 61

const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
const BLACK = new Set([1, 3, 6, 8, 10]);

/** Equal-tempered frequency, A4 (MIDI 69) = 440 Hz. */
export function midiToFreq(note: MidiNote, a4 = 440): number {
  return a4 * 2 ** ((note - 69) / 12);
}

/** Nearest MIDI note for a frequency (may be fractional before rounding). */
export function freqToMidi(freq: number, a4 = 440): number {
  return 69 + 12 * Math.log2(freq / a4);
}

/** "C4", "F#2", ... (scientific pitch, MIDI 60 = C4). */
export function noteName(note: MidiNote): string {
  const pc = ((note % 12) + 12) % 12;
  const octave = Math.floor(note / 12) - 1;
  return `${NAMES[pc]}${octave}`;
}

export function isBlackKey(note: MidiNote): boolean {
  return BLACK.has(((note % 12) + 12) % 12);
}

export function inKeyboardRange(note: MidiNote): boolean {
  return Number.isInteger(note) && note >= KEYBOARD_LOW && note <= KEYBOARD_HIGH;
}

/** All 61 keys, low to high. */
export function keyboardNotes(): MidiNote[] {
  return Array.from({ length: KEYBOARD_KEYS }, (_, i) => KEYBOARD_LOW + i);
}
