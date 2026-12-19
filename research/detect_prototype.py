"""Phase 0 detection prototype: onset detection + per-key template matching.

Layout expected under research/recordings/ (48 kHz WAV, see research/README.md):

    calibration/<midi>.wav          one key per file, e.g. calibration/60.wav = C4
    test/<name>.wav                 test takes (single notes, triads, melody, two hands)
    test/<name>.json                labels: [{"onset": 0.512, "notes": [60, 64, 67]}, ...]

Usage:
    python detect_prototype.py                      # evaluate templates on all test takes
    python detect_prototype.py --baseline pyin      # also run librosa pyin (monophonic baseline)
    python detect_prototype.py --mode verify        # score-informed: verify the labelled notes

Prints precision/recall per range (low < 48 <= mid < 72 <= high) and for chords.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
from scipy.optimize import nnls

SR = 48000
N_FFT = 8192  # long window: resolves C2 partials (~5.9 Hz bins)
HOP = 256
LOW, HIGH = 36, 96
TEMPLATE_WINDOW = (0.03, 0.25)  # seconds after onset used to build/compare spectra
ONSET_TOLERANCE = 0.05  # s, onset match window for evaluation

ROOT = Path(__file__).parent
REC = ROOT / "recordings"


# --------------------------------------------------------------------------- spectra

def frame_spectrum(y: np.ndarray, onset: float) -> np.ndarray:
    """Average magnitude spectrum in TEMPLATE_WINDOW after `onset`, log-compressed."""
    a = int((onset + TEMPLATE_WINDOW[0]) * SR)
    b = int((onset + TEMPLATE_WINDOW[1]) * SR)
    seg = y[a : max(b, a + N_FFT)]
    if len(seg) < N_FFT:
        seg = np.pad(seg, (0, N_FFT - len(seg)))
    S = np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP, center=False))
    return np.log1p(10 * S.mean(axis=1))


def l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ------------------------------------------------------------------------- templates

def build_templates(cal_dir: Path) -> dict[int, np.ndarray]:
    templates: dict[int, np.ndarray] = {}
    for wav in sorted(cal_dir.glob("*.wav")):
        note = int(wav.stem)
        y, _ = librosa.load(wav, sr=SR, mono=True)
        onsets = detect_onsets(y)
        onset = onsets[0] if len(onsets) else 0.0
        templates[note] = l2(frame_spectrum(y, onset))
    if not templates:
        raise SystemExit(f"No calibration WAVs in {cal_dir}")
    missing = sorted(set(range(LOW, HIGH + 1)) - templates.keys())
    if missing:
        print(f"warning: no calibration for {len(missing)} keys: {missing}")
    return templates


def detect_onsets(y: np.ndarray) -> np.ndarray:
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, backtrack=True)
    return librosa.frames_to_time(frames, sr=SR, hop_length=HOP)


# ------------------------------------------------------------------------- detection

def transcribe_frame(spec: np.ndarray, templates: dict[int, np.ndarray], threshold: float) -> list[int]:
    """Free-play: NNLS decomposition onto all fixed templates, keep strong activations."""
    notes = sorted(templates)
    W = np.stack([templates[n] for n in notes], axis=1)
    h, _ = nnls(W, spec)
    if h.max() <= 0:
        return []
    h = h / h.max()
    return [n for n, a in zip(notes, h) if a >= threshold]


def verify_frame(
    spec: np.ndarray, expected: list[int], templates: dict[int, np.ndarray], threshold: float
) -> list[int]:
    """Score-informed: decompose onto expected notes + neighbours; report expected notes that are present."""
    cands = sorted({n + d for n in expected for d in (-2, -1, 0, 1, 2)} & templates.keys())
    W = np.stack([templates[n] for n in cands], axis=1)
    h, _ = nnls(W, spec)
    if h.max() <= 0:
        return []
    h = h / h.max()
    act = dict(zip(cands, h))
    return [n for n in expected if act.get(n, 0) >= threshold]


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
        return f"P={p:6.1%}  R={r:6.1%}  (tp={self.tp} fp={self.fp} fn={self.fn})"


@dataclass
class Report:
    by_range: dict[str, Counts] = field(default_factory=lambda: {k: Counts() for k in ("low", "mid", "high")})
    single: Counts = field(default_factory=Counts)
    chords: Counts = field(default_factory=Counts)
    chord_exact: list[bool] = field(default_factory=list)
    missed_onsets: int = 0


def note_range(n: int) -> str:
    return "low" if n < 48 else "mid" if n < 72 else "high"


def evaluate(
    templates: dict[int, np.ndarray], test_dir: Path, mode: str, threshold: float, baseline: str | None
) -> None:
    takes = sorted(test_dir.glob("*.wav"))
    if not takes:
        raise SystemExit(f"No test WAVs in {test_dir}")

    rep = Report()
    base = Counts()
    for wav in takes:
        labels_path = wav.with_suffix(".json")
        if not labels_path.exists():
            print(f"skip {wav.name}: no labels")
            continue
        labels = json.loads(labels_path.read_text())
        y, _ = librosa.load(wav, sr=SR, mono=True)
        onsets = detect_onsets(y)

        for lab in labels:
            truth = set(lab["notes"])
            near = onsets[np.abs(onsets - lab["onset"]) <= ONSET_TOLERANCE] if len(onsets) else []
            if len(near) == 0:
                rep.missed_onsets += 1
                pred: set[int] = set()
            else:
                spec = frame_spectrum(y, float(near[0]))
                if mode == "verify":
                    pred = set(verify_frame(spec, sorted(truth), templates, threshold))
                else:
                    pred = set(transcribe_frame(spec, templates, threshold))

            for n in truth | pred:
                rep.by_range[note_range(n)].add(pred & {n}, truth & {n})
            (rep.chords if len(truth) > 1 else rep.single).add(pred, truth)
            if len(truth) > 1:
                rep.chord_exact.append(pred == truth)

            if baseline == "pyin" and len(truth) == 1:
                base.add(pyin_note(y, lab["onset"]), truth)

    print(f"\nmode={mode} threshold={threshold}  takes={len(takes)}  missed onsets={rep.missed_onsets}")
    for k, c in rep.by_range.items():
        print(f"  {k:5s} {c.row()}")
    print(f"  single {rep.single.row()}")
    print(f"  chords {rep.chords.row()}")
    if rep.chord_exact:
        print(f"  chord exact-match: {np.mean(rep.chord_exact):.1%} of {len(rep.chord_exact)}")
    if baseline == "pyin":
        print(f"  pyin baseline (single notes) {base.row()}")


def pyin_note(y: np.ndarray, onset: float) -> set[int]:
    a = int((onset + TEMPLATE_WINDOW[0]) * SR)
    b = int((onset + TEMPLATE_WINDOW[1] + 0.1) * SR)
    f0, voiced, _ = librosa.pyin(
        y[a:b], fmin=librosa.midi_to_hz(LOW - 1), fmax=librosa.midi_to_hz(HIGH + 1), sr=SR, frame_length=4096
    )
    f0 = f0[voiced]
    if len(f0) == 0:
        return set()
    return {int(round(float(np.median(librosa.hz_to_midi(f0)))))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["transcribe", "verify"], default="transcribe")
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--baseline", choices=["pyin"], default=None)
    ap.add_argument("--recordings", type=Path, default=REC, help="folder with calibration/ and test/")
    args = ap.parse_args()

    templates = build_templates(args.recordings / "calibration")
    print(f"templates: {len(templates)} keys")
    evaluate(templates, args.recordings / "test", args.mode, args.threshold, args.baseline)


if __name__ == "__main__":
    main()
