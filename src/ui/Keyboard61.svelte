<!--
  On-screen 61-key keyboard (C2..C7). SVG for now; may move to PixiJS together
  with FallingNotes in Phase 2 if rendering cost demands it.
-->
<script lang="ts">
  import { isBlackKey, keyboardNotes, noteName, type MidiNote } from '../music/notes';

  interface Props {
    /** Notes currently sounding (detected). */
    active?: ReadonlySet<MidiNote>;
    /** Notes the user should play next. */
    upcoming?: ReadonlySet<MidiNote>;
    showLabels?: boolean;
  }
  let { active = new Set(), upcoming = new Set(), showLabels = true }: Props = $props();

  const WHITE_W = 24;
  const WHITE_H = 120;
  const BLACK_W = 14;
  const BLACK_H = 75;

  const notes = keyboardNotes();
  const whites = notes.filter((n) => !isBlackKey(n));
  const whiteIndex = new Map(whites.map((n, i) => [n, i]));
  const blacks = notes
    .filter(isBlackKey)
    .map((n) => ({ note: n, x: (whiteIndex.get(n - 1) ?? 0) * WHITE_W + WHITE_W - BLACK_W / 2 }));
  const width = whites.length * WHITE_W;
</script>

<svg viewBox="0 0 {width} {WHITE_H}" class="keyboard" role="img" aria-label="61-key keyboard">
  {#each whites as n, i (n)}
    <rect
      x={i * WHITE_W}
      y="0"
      width={WHITE_W}
      height={WHITE_H}
      class={['white', { active: active.has(n), upcoming: upcoming.has(n) }]}
    />
    {#if showLabels && n % 12 === 0}
      <text x={i * WHITE_W + WHITE_W / 2} y={WHITE_H - 8} text-anchor="middle">{noteName(n)}</text>
    {/if}
  {/each}
  {#each blacks as b (b.note)}
    <rect
      x={b.x}
      y="0"
      width={BLACK_W}
      height={BLACK_H}
      class={['black', { active: active.has(b.note), upcoming: upcoming.has(b.note) }]}
    />
  {/each}
</svg>

<style>
  .keyboard {
    width: 100%;
    height: auto;
    display: block;
    user-select: none;
  }
  .white {
    fill: #fafafa;
    stroke: #333;
    stroke-width: 1;
  }
  .black {
    fill: #1b1b1b;
    stroke: #000;
  }
  .upcoming {
    fill: #9cc9ff;
  }
  .active {
    fill: #3ddc84;
  }
  text {
    font: 9px system-ui, sans-serif;
    fill: #777;
    pointer-events: none;
  }
</style>
