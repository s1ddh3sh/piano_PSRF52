/**
 * Lesson state machine (Phase 2). Types are fixed now (PLAN.md §5) so the UI
 * and scoring can be built against them.
 */
export type LessonMode = 'wait' | 'play-along' | 'free';
export type Judgement = 'perfect' | 'good' | 'early' | 'late' | 'wrong' | 'missed';
