<!--
  Phase 1 input screen: pick the audio device, check level/clipping, toggle
  monitoring, and see input on the keyboard. A USB-MIDI keyboard can also be
  connected to test everything above the NoteInput layer.
-->
<script lang="ts">
  import { onDestroy } from 'svelte';
  import { SvelteSet } from 'svelte/reactivity';
  import Keyboard61 from '../Keyboard61.svelte';
  import { AudioNoteInput, type LevelReading } from '../../input/AudioNoteInput';
  import { MidiNoteInput } from '../../input/MidiNoteInput';
  import type { NoteEvent, NoteInput } from '../../input/NoteInput';
  import {
    listAudioInputs,
    rememberInputDevice,
    rememberedInputDevice,
    type AudioInputDevice,
  } from '../../input/devices';

  interface Props {
    ctx: AudioContext;
  }
  let { ctx }: Props = $props();

  let devices = $state<AudioInputDevice[]>([]);
  let deviceId = $state<string>(rememberedInputDevice() ?? '');
  let audio = $state<AudioNoteInput | null>(null);
  let midi = $state<MidiNoteInput | null>(null);
  let level = $state<LevelReading>({ rms: 0, peak: 0, clipped: false, time: 0 });
  let clipping = $state(false);
  let clipTimer: ReturnType<typeof setTimeout> | undefined;
  let monitoring = $state(false);
  let onsetCount = $state(0);
  let error = $state('');
  const active = new SvelteSet<number>();
  const cleanups: (() => void)[] = [];

  const toDb = (v: number) => (v > 0 ? 20 * Math.log10(v) : -Infinity);
  const meterPct = (v: number) => Math.max(0, Math.min(100, ((toDb(v) + 60) / 60) * 100));

  async function refreshDevices() {
    error = '';
    try {
      devices = await listAudioInputs();
      if (!devices.some((d) => d.deviceId === deviceId)) deviceId = devices[0]?.deviceId ?? '';
    } catch (e) {
      error = `Could not list devices: ${String(e)}`;
    }
  }

  function attach(input: NoteInput) {
    cleanups.push(
      input.onEvent((e: NoteEvent) => {
        if (e.type === 'on') active.add(e.note);
        else active.delete(e.note);
      }),
    );
  }

  async function startAudio() {
    error = '';
    stopAudio();
    try {
      const input = new AudioNoteInput(ctx, { deviceId: deviceId || null });
      await input.start();
      input.setMonitoring(monitoring);
      rememberInputDevice(deviceId);
      attach(input);
      cleanups.push(
        input.onLevel((l) => {
          level = l;
          if (l.clipped) {
            clipping = true;
            clearTimeout(clipTimer);
            clipTimer = setTimeout(() => (clipping = false), 1500);
          }
        }),
        input.onOnset(() => onsetCount++),
      );
      audio = input;
    } catch (e) {
      error = `Audio input failed: ${String(e)}`;
    }
  }

  function stopAudio() {
    audio?.stop();
    audio = null;
  }

  async function startMidi() {
    error = '';
    try {
      const input = new MidiNoteInput(ctx);
      await input.start();
      attach(input);
      midi = input;
    } catch (e) {
      error = String(e);
    }
  }

  function toggleMonitoring() {
    monitoring = !monitoring;
    audio?.setMonitoring(monitoring);
  }

  refreshDevices();

  onDestroy(() => {
    clearTimeout(clipTimer);
    cleanups.forEach((c) => c());
    stopAudio();
    midi?.stop();
  });
</script>

<section>
  <h2>Input</h2>

  <div class="row">
    <label>
      Audio input
      <select bind:value={deviceId} disabled={!!audio}>
        {#each devices as d (d.deviceId)}
          <option value={d.deviceId}>{d.label}</option>
        {/each}
      </select>
    </label>
    <button onclick={refreshDevices} disabled={!!audio}>Refresh</button>
    {#if audio}
      <button onclick={stopAudio}>Stop audio</button>
    {:else}
      <button onclick={startAudio}>Start audio</button>
    {/if}
    <label><input type="checkbox" checked={monitoring} onchange={toggleMonitoring} /> Monitoring</label>
    <button onclick={startMidi} disabled={!!midi}>{midi ? 'MIDI connected' : 'Connect MIDI'}</button>
  </div>

  <div class="meter" aria-label="Input level">
    <div class="rms" style:width="{meterPct(level.rms)}%"></div>
    <div class="peak" style:left="{meterPct(level.peak)}%"></div>
  </div>
  <p class="status">
    Peak {toDb(level.peak).toFixed(1)} dBFS · onsets: {onsetCount}
    {#if clipping}
      <strong class="clip">CLIPPING: lower the keyboard volume</strong>
    {/if}
  </p>

  {#if error}<p class="error">{error}</p>{/if}

  <Keyboard61 {active} />

  <p class="hint">
    Audio note detection isn't available yet: the detector algorithm is chosen in Phase 0
    (research/). Audio currently shows level and onsets. MIDI keyboards light up the keys.
  </p>
</section>

<style>
  .row {
    display: flex;
    gap: 0.75rem;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
  }
  .meter {
    position: relative;
    height: 12px;
    background: #222;
    border-radius: 3px;
    overflow: hidden;
  }
  .rms {
    height: 100%;
    background: linear-gradient(90deg, #3ddc84 70%, #f5c542 90%, #e5484d);
  }
  .peak {
    position: absolute;
    top: 0;
    width: 2px;
    height: 100%;
    background: #fff;
  }
  .status {
    font-variant-numeric: tabular-nums;
  }
  .clip,
  .error {
    color: #e5484d;
  }
  .hint {
    color: #888;
    font-size: 0.9em;
  }
</style>
