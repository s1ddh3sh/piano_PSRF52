import { NoteEventEmitter, type NoteEvent, type NoteInput } from './NoteInput';

/**
 * Web MIDI → NoteEvent. For USB-MIDI keyboards (PLAN.md §1, "Future" setup).
 * Event times are converted from performance.now() to AudioContext time so the
 * engine only ever sees one clock.
 */
export class MidiNoteInput implements NoteInput {
  readonly latencyEstimate = 0.005;
  private readonly emitter = new NoteEventEmitter();
  private access: MIDIAccess | null = null;
  private readonly onMessage = (msg: MIDIMessageEvent): void => this.handle(msg);

  constructor(private readonly ctx: AudioContext) {}

  async start(): Promise<void> {
    if (!('requestMIDIAccess' in navigator)) {
      throw new Error('Web MIDI is not available in this browser (use Chromium).');
    }
    this.access = await navigator.requestMIDIAccess();
    this.access.inputs.forEach((input) => input.addEventListener('midimessage', this.onMessage));
    this.access.onstatechange = (e: Event) => {
      const port = (e as MIDIConnectionEvent).port;
      if (port instanceof MIDIInput && port.state === 'connected') {
        port.removeEventListener('midimessage', this.onMessage);
        port.addEventListener('midimessage', this.onMessage);
      }
    };
  }

  stop(): void {
    this.access?.inputs.forEach((input) => input.removeEventListener('midimessage', this.onMessage));
    if (this.access) this.access.onstatechange = null;
    this.access = null;
  }

  onEvent(cb: (e: NoteEvent) => void): () => void {
    return this.emitter.on(cb);
  }

  private handle(msg: MIDIMessageEvent): void {
    const data = msg.data;
    if (!data || data.length < 3) return;
    const status = data[0]! & 0xf0;
    const note = data[1]!;
    const velocity = data[2]!;
    // performance.now() and msg.timeStamp share a clock; map to AudioContext time.
    const ageSec = (performance.now() - msg.timeStamp) / 1000;
    const time = this.ctx.currentTime - Math.max(0, ageSec);

    if (status === 0x90 && velocity > 0) {
      this.emitter.emit({ type: 'on', note, time, confidence: 1 });
    } else if (status === 0x80 || (status === 0x90 && velocity === 0)) {
      this.emitter.emit({ type: 'off', note, time, confidence: 1 });
    }
  }
}
