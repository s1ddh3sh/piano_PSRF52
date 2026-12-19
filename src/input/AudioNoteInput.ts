import { NoteEventEmitter, type MidiNote, type NoteEvent, type NoteInput } from './NoteInput';
import { DETECTOR_PROCESSOR_NAME, type FromWorklet, type ToWorklet } from './worklet/protocol';
import type { TemplateSet } from './worklet/templates';
import detectorUrl from './worklet/detector.worklet.ts?worker&url';

export interface LevelReading {
  rms: number;
  peak: number;
  clipped: boolean;
  time: number;
}

export interface AudioNoteInputOptions {
  deviceId?: string | null;
}

/**
 * Audio (line-in or mic) → NoteEvent via the detector AudioWorklet.
 * Browser processing is always disabled: it distorts the signal (PLAN.md §7).
 */
export class AudioNoteInput implements NoteInput {
  private readonly emitter = new NoteEventEmitter();
  private readonly levelListeners = new Set<(l: LevelReading) => void>();
  private readonly onsetListeners = new Set<(time: number) => void>();
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private node: AudioWorkletNode | null = null;
  private sink: GainNode | null = null;
  private monitor: GainNode | null = null;
  private monitorEnabled = false;

  constructor(
    private readonly ctx: AudioContext,
    private readonly opts: AudioNoteInputOptions = {},
  ) {}

  /** Device input latency + one onset window; refined by the latency tool in Phase 1. */
  get latencyEstimate(): number {
    // `latency` is a Chromium extension not yet in lib.dom.
    const settings = this.stream?.getAudioTracks()[0]?.getSettings() as
      | (MediaTrackSettings & { latency?: number })
      | undefined;
    const trackLatency = settings?.latency ?? 0.01;
    return trackLatency + this.ctx.baseLatency + 1024 / this.ctx.sampleRate;
  }

  async start(): Promise<void> {
    if (this.node) return;
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: this.opts.deviceId ? { exact: this.opts.deviceId } : undefined,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: { ideal: 2 },
      },
    });
    await this.ctx.audioWorklet.addModule(detectorUrl);
    if (this.ctx.state === 'suspended') await this.ctx.resume();

    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, DETECTOR_PROCESSOR_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    // A silent path to the destination keeps the worklet pulled by the graph.
    this.sink = this.ctx.createGain();
    this.sink.gain.value = 0;
    this.source.connect(this.node).connect(this.sink).connect(this.ctx.destination);

    this.monitor = this.ctx.createGain();
    this.monitor.gain.value = this.monitorEnabled ? 1 : 0;
    this.source.connect(this.monitor).connect(this.ctx.destination);

    this.node.port.onmessage = (e: MessageEvent<FromWorklet>) => this.handle(e.data);
  }

  stop(): void {
    this.node?.port.close();
    this.source?.disconnect();
    this.node?.disconnect();
    this.sink?.disconnect();
    this.monitor?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = this.source = this.node = this.sink = this.monitor = null;
  }

  onEvent(cb: (e: NoteEvent) => void): () => void {
    return this.emitter.on(cb);
  }

  setExpected(notes: MidiNote[] | null): void {
    this.send({ type: 'expected', notes });
  }

  setTemplates(set: TemplateSet | null): void {
    this.send({ type: 'templates', set });
  }

  /** Play the keyboard's sound through the laptop (plugging into PHONES mutes its speakers). */
  setMonitoring(enabled: boolean): void {
    this.monitorEnabled = enabled;
    this.monitor?.gain.setTargetAtTime(enabled ? 1 : 0, this.ctx.currentTime, 0.01);
  }

  onLevel(cb: (l: LevelReading) => void): () => void {
    this.levelListeners.add(cb);
    return () => {
      this.levelListeners.delete(cb);
    };
  }

  /** Raw onsets, for debugging and the latency tool. */
  onOnset(cb: (time: number) => void): () => void {
    this.onsetListeners.add(cb);
    return () => {
      this.onsetListeners.delete(cb);
    };
  }

  private send(msg: ToWorklet): void {
    this.node?.port.postMessage(msg);
  }

  private handle(msg: FromWorklet): void {
    switch (msg.type) {
      case 'level':
        for (const cb of this.levelListeners) cb(msg);
        break;
      case 'onset':
        for (const cb of this.onsetListeners) cb(msg.time);
        break;
      case 'note':
        this.emitter.emit(msg.event);
        break;
    }
  }
}
