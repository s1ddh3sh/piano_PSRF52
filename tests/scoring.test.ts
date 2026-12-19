import { describe, expect, it } from 'vitest';
import { judge } from '../src/engine/Scoring';

describe('judge', () => {
  const chord = [60, 64, 67];

  it('grades timing with the default windows', () => {
    expect(judge(60, 0, chord)).toBe('perfect');
    expect(judge(64, -0.05, chord)).toBe('perfect');
    expect(judge(67, 0.1, chord)).toBe('good');
    expect(judge(60, -0.2, chord)).toBe('early');
    expect(judge(60, 0.2, chord)).toBe('late');
    expect(judge(60, 0.5, chord)).toBe('missed');
  });

  it('marks notes outside the expected set as wrong', () => {
    expect(judge(62, 0, chord)).toBe('wrong');
  });
});
