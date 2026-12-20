"""Phase 0 detection prototype: onset detection + per-key template matching.

Layout expected under research/recordings/ (48 kHz WAV, see research/README.md):

    calibration/<midi>.wav          one key per file, e.g. calibration/60.wav = C4
    test/<name>.wav                 test takes (single notes, triads, melody, two hands)
    test/<name>.json                labels: [{"onset": 0.512, "notes": [60, 64, 67]}, ...]

Usage:
    python detect_prototype.py                       # verify + transcribe, default window
    python detect_prototype.py --window 0.05         # analysis window after the onset (latency!)
    python detect_prototype.py --baseline pyin       # also run librosa pyin (monophonic baseline)
    python detect_prototype.py --verbose             # list every miss / false accept

Method (PLAN.md §2):
  * Representation: log-frequency magnitude spectrum (1/3 semitone bins), linear magnitude so
    that notes add up (needed for NNLS).
  * Onset difference: spectrum of a window just after the onset minus the same-length window
    just before it, negative part dropped. Removes the background noise and notes that were
    already sounding (held left hand, previous note fading out).
  * Templates: the same onset difference for each calibration key, L2-normalised.
  * verify (score-informed): NNLS onto the expected notes plus their likely confusions
    (±1, ±2 semitones, ±octave). A note counts as played if it carries a clear share of the
    activation and beats its neighbours.
  * transcribe (free play): NNLS onto all 61 templates, keep strong local maxima.

Evaluation:
  * verify, positive trials: expect exactly what was played → should accept.
  * verify, wrong-expectation trials: one expected note moved by ±1, ±2 or ±12 semitones →
    should reject that note. Without these, a detector that always says "yes" scores 100%.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
from scipy.optimize import nnls

from record import find_onsets

SR = 48000
LOW, HIGH = 36, 96
ONSET_TOLERANCE = 0.05  # s, onset match window for evaluation
ROOT = Path(__file__).parent
REC = ROOT / "recordings"


# ------------------------------------------------------------------------- parameters

@dataclass
class Params:
    window: float = 0.10  # seconds analysed after the onset (≈ detection latency)
    gap: float = 0.01  # seconds skipped on each side of the onset
    n_fft: int = 16384  # zero-padded FFT size (interpolation only; resolution comes from `window`)
    bins_per_semitone: int = 3
    fmin_midi: float = 33.0
    fmax_midi: float = 124.0  # ~10.5 kHz
    gamma: float = 0.3  # magnitude compression: evens out loud and quiet notes (chosen by AUC sweep)
    # verify
    share: float = 0.05  # guard against "nothing played": activation ≥ share × the strongest
    # In chords, a note's lower octave mimics its overtones (the laptop mic barely hears low
    # fundamentals). False: don't let the octave below veto a chord note. Fewer stuck chords,
    # but an octave slip inside a chord is missed more often (see RESULTS.md).
    strict_octaves: bool = False
    # transcribe
    threshold: float = 0.3


# ------------------------------------------------------------------------- spectra

class LogSpec:
    """Magnitude spectrum on a log-frequency axis (bins_per_semitone per semitone)."""

    def __init__(self, p: Params):
        self.p = p
        n_bins = int(round((p.fmax_midi - p.fmin_midi) * p.bins_per_semitone))
        centers = p.fmin_midi + (np.arange(n_bins) + 0.5) / p.bins_per_semitone
        edges = p.fmin_midi + np.arange(n_bins + 1) / p.bins_per_semitone
        self.center_hz = librosa.midi_to_hz(centers)
        self.fft_hz = np.fft.rfftfreq(p.n_fft, 1 / SR)
        edge_idx = np.searchsorted(self.fft_hz, librosa.midi_to_hz(edges))
        self.lo, self.hi = edge_idx[:-1], edge_idx[1:]

    def __call__(self, seg: np.ndarray) -> np.ndarray:
        n = len(seg)
        if n < 256:
            return np.zeros(len(self.lo))
        mag = np.abs(np.fft.rfft(seg * np.hanning(n), n=max(self.p.n_fft, n)))[: len(self.fft_hz)]
        out = np.interp(self.center_hz, self.fft_hz, mag)  # narrow bins (low end)
        for i, (a, b) in enumerate(zip(self.lo, self.hi)):
            if b > a:
                out[i] = max(out[i], mag[a:b].max())  # wide bins (high end): keep the peak
        return out


def onset_diff(y: np.ndarray, onset: float, spec: LogSpec) -> np.ndarray:
    """Positive spectral change across the onset: (after − before)₊."""
    p = spec.p
    a0, a1 = onset + p.gap, onset + p.gap + p.window
    b0, b1 = onset - p.gap - p.window, onset - p.gap
    after = y[int(a0 * SR) : int(a1 * SR)]
    before = y[max(0, int(b0 * SR)) : max(0, int(b1 * SR))]
    sa = spec(after) ** p.gamma
    sb = spec(before) ** p.gamma if len(before) >= 256 else np.zeros_like(sa)
    return np.clip(sa - sb, 0, None)


def l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ------------------------------------------------------------------------- onsets

def detect_onsets(y: np.ndarray) -> np.ndarray:
    """Key presses: bands that get louder and stay louder (record.find_onsets).

    librosa's generic onset detector fires on the laptop mic's background noise (hundreds of
    false onsets per minute), which also put calibration templates at the wrong moment.
    Caveat: the test labels were made with this same detector, so onset accuracy itself is
    not measured here. It was checked when recording: every take had the expected number of presses.
    It also looks ~100 ms ahead; the real-time onset stage is a Phase 1 task.
    """
    return find_onsets(y)


def calibration_onset(y: np.ndarray) -> float:
    """The key press in a calibration take (the recorder checked there is exactly one)."""
    onsets = find_onsets(y)
    return float(onsets[0]) if len(onsets) else 0.0


# ------------------------------------------------------------------------- templates

def build_templates(cal_dir: Path, spec: LogSpec) -> dict[int, np.ndarray]:
    templates: dict[int, np.ndarray] = {}
    for wav in sorted(cal_dir.glob("*.wav")):
        note = int(wav.stem)
        y, _ = librosa.load(wav, sr=SR, mono=True)
        templates[note] = l2(onset_diff(y, calibration_onset(y), spec))
    if not templates:
        raise SystemExit(f"No calibration WAVs in {cal_dir}")
    missing = sorted(set(range(LOW, HIGH + 1)) - templates.keys())
    if missing:
        print(f"warning: no calibration for {len(missing)} keys: {missing}")
    return templates


# ------------------------------------------------------------------------- detection

CONFUSIONS = (-12, -2, -1, 1, 2, 12)


def verify(d: np.ndarray, expected: list[int], templates: dict[int, np.ndarray], p: Params) -> set[int]:
    """Score-informed: which of the expected notes were played?

    NNLS onto the expected notes plus what each could be confused with (±1, ±2 semitones,
    ±octave). A note counts as played when it is stronger than every one of its confusions
    that isn't itself expected. No fitted threshold: "beats its alternatives".
    """
    cands = sorted({n + c for n in expected for c in (0, *CONFUSIONS)} & templates.keys())
    W = np.stack([templates[n] for n in cands], axis=1)
    act_v, _ = nnls(W, d)
    act = dict(zip(cands, act_v))
    top = max(act_v.max(), 1e-12)
    found = set()
    for n in expected:
        if act.get(n, 0.0) < p.share * top:
            continue
        confusions = CONFUSIONS if len(expected) == 1 or p.strict_octaves else tuple(c for c in CONFUSIONS if c != -12)
        rivals = [n + c for c in confusions if n + c not in expected and n + c in act]
        if all(act[n] > act[r] for r in rivals):
            found.add(n)
    return found


def transcribe(d: np.ndarray, templates: dict[int, np.ndarray], p: Params) -> set[int]:
    """Free play: NNLS onto all templates, keep strong local maxima."""
    notes = sorted(templates)
    W = np.stack([templates[n] for n in notes], axis=1)
    h, _ = nnls(W, d)
    if h.max() <= 0:
        return set()
    h = h / h.max()
    act = dict(zip(notes, h))
    return {
        n for n in notes
        if act[n] >= p.threshold and all(act.get(n + c, 0) <= act[n] for c in (-1, 1))
    }


# ------------------------------------------------------------------------ evaluation

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, pred: set[int], truth: set[int]) -> None:
        self.tp += len(pred & truth)
        self.fp += len(pred - truth)
        self.fn += len(truth - pred)

    def row(self) -> str:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")
        return f"precision {p:6.1%}  recall {r:6.1%}  (tp={self.tp} fp={self.fp} fn={self.fn})"


def pct(k: int, n: int) -> str:
    return f"{k / n:6.1%} ({k}/{n})" if n else "   n/a"


def note_range(n: int) -> str:
    return "low " if n < 48 else "mid " if n < 72 else "high"


@dataclass
class Event:
    take: str
    onset: float
    truth: list[int]
    d: np.ndarray | None  # onset difference spectrum, None if the onset was missed
    y: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))


def load_events(test_dir: Path, spec: LogSpec) -> tuple[list[Event], int]:
    takes = sorted(test_dir.glob("*.wav"))
    if not takes:
        raise SystemExit(f"No test WAVs in {test_dir}")
    events: list[Event] = []
    extra_onsets = 0
    for wav in takes:
        labels_path = wav.with_suffix(".json")
        if not labels_path.exists():
            print(f"skip {wav.name}: no labels")
            continue
        labels = json.loads(labels_path.read_text())
        y, _ = librosa.load(wav, sr=SR, mono=True)
        onsets = detect_onsets(y)
        used = set()
        for lab in labels:
            dist = np.abs(onsets - lab["onset"]) if len(onsets) else np.array([])
            if len(dist) and dist.min() <= ONSET_TOLERANCE:
                k = int(dist.argmin())
                used.add(k)
                events.append(Event(wav.stem, float(onsets[k]), lab["notes"], onset_diff(y, float(onsets[k]), spec), y))
            else:
                events.append(Event(wav.stem, lab["onset"], lab["notes"], None, y))
        extra_onsets += len(onsets) - len(used)
    return events, extra_onsets


def wrong_expectation(truth: list[int], i: int) -> tuple[list[int], int] | None:
    """Move one note of `truth` by a likely confusion (cycled by i). Returns (expected, moved note)."""
    for k in range(len(CONFUSIONS)):
        c = CONFUSIONS[(i + k) % len(CONFUSIONS)]
        j = (i // len(CONFUSIONS)) % len(truth)
        moved = truth[j] + c
        if LOW <= moved <= HIGH and moved not in truth:
            return [*truth[:j], moved, *truth[j + 1 :]], moved
    return None


def evaluate(events: list[Event], extra_onsets: int, templates: dict[int, np.ndarray], p: Params,
             baseline: str | None, verbose: bool) -> None:
    missed = sum(e.d is None for e in events)
    singles = [e for e in events if len(e.truth) == 1]
    chords = [e for e in events if len(e.truth) > 1]
    print(f"\nwindow={p.window * 1000:.0f} ms after onset   events={len(events)} "
          f"({len(singles)} single, {len(chords)} chords)   missed onsets={missed}   extra onsets={extra_onsets}")

    # ---- verify
    ok_single = ok_chord = 0
    by_range = {r: [0, 0] for r in ("low ", "mid ", "high")}
    fa = {"single": [0, 0], "chord": [0, 0]}
    for i, e in enumerate(events):
        kind = "single" if len(e.truth) == 1 else "chord"
        found = verify(e.d, e.truth, templates, p) if e.d is not None else set()
        for n in e.truth:
            by_range[note_range(n)][0] += n in found
            by_range[note_range(n)][1] += 1
        if found == set(e.truth):
            ok_single += kind == "single"
            ok_chord += kind == "chord"
        elif verbose:
            print(f"   miss   {e.take:16s} @{e.onset:5.2f}s  played {names(e.truth):12s} accepted {names(sorted(found))}")
        wrong = wrong_expectation(e.truth, i)
        if wrong and e.d is not None:
            exp, moved = wrong
            accepted = moved in verify(e.d, exp, templates, p)
            fa[kind][0] += accepted
            fa[kind][1] += 1
            if accepted and verbose:
                print(f"   false+ {e.take:16s} @{e.onset:5.2f}s  played {names(e.truth):12s} expected {names(exp)} → accepted {name(moved)}")

    print("  VERIFY (app knows what should be played)")
    print(f"    single notes accepted     {pct(ok_single, len(singles))}   target ≥ 95%")
    print(f"    chords fully accepted     {pct(ok_chord, len(chords))}   target ≥ 90%")
    print("    notes accepted by range   " + "  ".join(f"{r.strip()} {pct(*v)}" for r, v in by_range.items()))
    print(f"    wrong note accepted       single {pct(*fa['single'])}   chord {pct(*fa['chord'])}   (lower is better)")

    # ---- transcribe
    tr_single, tr_chord = Counts(), Counts()
    tr_exact = 0
    for e in events:
        pred = transcribe(e.d, templates, p) if e.d is not None else set()
        (tr_single if len(e.truth) == 1 else tr_chord).add(pred, set(e.truth))
        tr_exact += pred == set(e.truth)
    print("  TRANSCRIBE (free play, no expectation)")
    print(f"    single notes  {tr_single.row()}")
    print(f"    chords        {tr_chord.row()}")
    print(f"    events exactly right      {pct(tr_exact, len(events))}")

    if baseline == "pyin":
        b = Counts()
        for e in singles:
            b.add(pyin_note(e.y, e.onset, p), set(e.truth))
        print(f"  pyin baseline, single notes  {b.row()}")


NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def names(ns: list[int]) -> str:
    return "+".join(name(n) for n in ns) or "-"


def pyin_note(y: np.ndarray, onset: float, p: Params) -> set[int]:
    a = int((onset + p.gap) * SR)
    b = int((onset + p.gap + max(p.window, 0.1)) * SR)
    f0, voiced, _ = librosa.pyin(
        y[a:b], fmin=librosa.midi_to_hz(LOW - 1), fmax=librosa.midi_to_hz(HIGH + 1), sr=SR, frame_length=4096
    )
    f0 = f0[voiced]
    if len(f0) == 0:
        return set()
    return {int(round(float(np.median(librosa.hz_to_midi(f0)))))}


def evaluate_progressive(windows: list[float], rec: Path, share: float, strict: bool, verbose: bool) -> None:
    """Wait-mode behaviour: re-check at each window length, accept at the first that verifies.

    Reports how many events are accepted by each latency, and how often a wrong expectation is
    accepted at *any* check (more checks = more chances for a false accept).
    """
    windows = sorted(windows)
    per_w = []
    for w in windows:
        p = Params(window=w, share=share, strict_octaves=strict)
        spec = LogSpec(p)
        per_w.append((p, build_templates(rec / "calibration", spec), load_events(rec / "test", spec)[0]))
    events0 = per_w[0][2]
    acc_at: dict[str, list[float | None]] = {"single": [], "chord": []}
    fa = {"single": [0, 0], "chord": [0, 0]}
    for i, e0 in enumerate(events0):
        kind = "single" if len(e0.truth) == 1 else "chord"
        when = None
        for p, T, evs in per_w:
            e = evs[i]
            if e.d is not None and verify(e.d, e.truth, T, p) == set(e0.truth):
                when = p.window
                break
        acc_at[kind].append(when)
        if when is None and verbose:
            print(f"   miss   {e0.take:16s} @{e0.onset:5.2f}s  played {names(e0.truth)}")
        wrong = wrong_expectation(e0.truth, i)
        if wrong:
            exp, moved = wrong
            hit = any(evs[i].d is not None and moved in verify(evs[i].d, exp, T, p) for p, T, evs in per_w)
            fa[kind][0] += hit
            fa[kind][1] += 1
            if hit and verbose:
                print(f"   false+ {e0.take:16s} @{e0.onset:5.2f}s  played {names(e0.truth)} expected {names(exp)}")
    print(f"\nPROGRESSIVE VERIFY (checks at {', '.join(f'{w * 1000:.0f}' for w in windows)} ms; accept at the first that verifies)")
    for kind in ("single", "chord"):
        xs = acc_at[kind]
        row = "  ".join(f"≤{w * 1000:.0f} ms {pct(sum(1 for x in xs if x is not None and x <= w), len(xs))}" for w in windows)
        print(f"  {kind:6s} accepted by   {row}")
    print(f"  wrong note accepted at any check   single {pct(*fa['single'])}   chord {pct(*fa['chord'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=float, nargs="+", default=[Params.window],
                    help="seconds analysed after the onset; several values = latency sweep")
    ap.add_argument("--share", type=float, default=Params.share)
    ap.add_argument("--threshold", type=float, default=Params.threshold)
    ap.add_argument("--baseline", choices=["pyin"], default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--strict-octaves", action="store_true", help="let the octave below veto chord notes too")
    ap.add_argument("--progressive", action="store_true",
                    help="wait-mode evaluation: re-check at each --window, accept at the first that verifies")
    ap.add_argument("--recordings", type=Path, default=REC, help="folder with calibration/ and test/")
    args = ap.parse_args()

    if args.progressive:
        evaluate_progressive(args.window, args.recordings, args.share, args.strict_octaves, args.verbose)
        return
    for w in args.window:
        p = Params(window=w, share=args.share, threshold=args.threshold, strict_octaves=args.strict_octaves)
        spec = LogSpec(p)
        templates = build_templates(args.recordings / "calibration", spec)
        events, extra = load_events(args.recordings / "test", spec)
        evaluate(events, extra, templates, p, args.baseline, args.verbose)


if __name__ == "__main__":
    main()
