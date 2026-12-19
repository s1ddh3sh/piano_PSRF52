import { describe, expect, it } from 'vitest';
import {
  KEYBOARD_KEYS,
  freqToMidi,
  inKeyboardRange,
  isBlackKey,
  keyboardNotes,
  midiToFreq,
  noteName,
} from '../src/music/notes';

describe('notes', () => {
  it('covers the PSR-F52 range C2..C7 with 61 keys', () => {
    const keys = keyboardNotes();
    expect(keys).toHaveLength(61);
    expect(KEYBOARD_KEYS).toBe(61);
    expect(noteName(keys[0]!)).toBe('C2');
    expect(noteName(keys[60]!)).toBe('C7');
    expect(keys.filter((n) => !isBlackKey(n))).toHaveLength(36);
  });

  it('converts between MIDI and frequency', () => {
    expect(midiToFreq(69)).toBeCloseTo(440);
    expect(midiToFreq(36)).toBeCloseTo(65.406, 2);
    expect(midiToFreq(96)).toBeCloseTo(2093.0, 0);
    expect(freqToMidi(261.626)).toBeCloseTo(60, 3);
  });

  it('names notes in scientific pitch', () => {
    expect(noteName(60)).toBe('C4');
    expect(noteName(61)).toBe('C#4');
    expect(isBlackKey(61)).toBe(true);
    expect(inKeyboardRange(35)).toBe(false);
    expect(inKeyboardRange(96)).toBe(true);
  });
});
