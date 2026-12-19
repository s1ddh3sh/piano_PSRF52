"""Guided recorder for the Phase 0 data set. Tells you what to play, records it, checks it.

Steps (run from research/ with the venv active):

    python record.py level        # 1. set the keyboard volume (no clipping, not too quiet)
    python record.py calibrate    # 2. all 61 keys, one at a time        → recordings/calibration/<midi>.wav
    python record.py test         # 3. single notes, triads, melody, hands → recordings/test/<name>.wav + .json
    python record.py check        # re-check everything already recorded

Every take is checked right away:
  * level   - not silent, not clipping
  * presses - exactly the expected number of key presses (no double-taps or bumps)
  * pitch   - the notes heard are the notes asked for

If a check fails you can retry, keep it anyway, or skip it. Re-running a step skips takes that
already pass, so you can stop with q at any time and continue later. Use --redo to record everything again.

Input: arecord's "default" device, i.e. the input selected in your system sound settings
(choose the USB sound card there), or pass --device, e.g. --device plughw:2,0 (see `arecord -l`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 48000
LOW, HIGH = 36, 96
REC = Path(__file__).parent / "recordings"

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(m: int) -> str:
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def key_hint(m: int) -> str:
    """Where the key is on a 61-key board: 'key 25 of 61 from the left, white'."""
    colour = "black" if m % 12 in (1, 3, 6, 8, 10) else "white"
    extra = " (middle C)" if m == 60 else ""
    return f"key {m - LOW + 1} of 61 from the left, {colour}{extra}"


# ------------------------------------------------------------------------- test set

@dataclass
class Item:
    """One take. `events` is the expected sequence; each event is the set of notes pressed together."""

    file: str
    prompt: str
    events: list[list[int]]
    seconds: float


def test_items() -> list[Item]:
    items: list[Item] = []
    # Single notes spread over the whole range, white and black keys (a fresh take, not the calibration).
    for m in [36, 39, 43, 47, 50, 54, 57, 60, 61, 64, 68, 71, 74, 78, 81, 85, 88, 92, 96]:
        items.append(Item(f"single_{m}", f"Play {name(m)} once ({key_hint(m)}), hold ~1 s", [[m]], 2.5))
    # Triads: root position and inversions, low to high.
    triads = {
        "C3": [48, 52, 55], "F3": [53, 57, 60], "G3": [55, 59, 62], "Am3": [57, 60, 64],
        "C4": [60, 64, 67], "C4_inv1": [64, 67, 72], "C4_inv2": [67, 72, 76],
        "Dm4": [62, 65, 69], "G4": [67, 71, 74], "F5": [77, 81, 84],
    }
    for label, notes in triads.items():
        pretty = " + ".join(name(n) for n in notes)
        items.append(Item(f"triad_{label}", f"Play the chord {pretty} together once, hold ~1 s", [notes], 2.5))
    # Melody: Ode to Joy (Beethoven), C position, right hand.
    melody = [64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62]
    items.append(Item(
        "melody_ode",
        "Play this melody at a relaxed pace (~1 note per 0.6 s), right hand:\n      "
        + " ".join(name(n) for n in melody),
        [[n] for n in melody], 14.0,
    ))
    # Two hands: left-hand bass under a simple right-hand line. "A+B" = press together.
    hands = [[48, 64], [67], [53, 65], [69], [55, 67], [71], [48, 72]]
    items.append(Item(
        "twohand_simple",
        "Play these steps in order, slowly (A+B = left and right hand together):\n      "
        + "  ".join("+".join(name(n) for n in ev) for ev in hands),
        hands, 14.0,
    ))
    return items


def calibration_items() -> list[Item]:
    return [
        Item(str(m), f"Press {name(m)} ({key_hint(m)}), hold ~1 s, release", [[m]], 2.5)
        for m in range(LOW, HIGH + 1)
    ]


# ------------------------------------------------------------------------- analysis

@dataclass
class Check:
    ok: bool = True
    lines: list[str] = field(default_factory=list)
    onsets: list[float] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.lines.append(f"  ✗ {msg}")

    def good(self, msg: str) -> None:
        self.lines.append(f"  ✓ {msg}")


def load(path: Path) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


ONSET_HOP = 256  # 5.3 ms


def find_onsets(y: np.ndarray) -> np.ndarray:
    """Key presses = frequency bands that get louder and *stay* louder.

    Compares each band's level over the whole 30-100 ms after a frame (its minimum) with the
    10-40 ms before it. A real key press raises its bands for far longer than that; clicks,
    thumps and releases don't, so they're ignored. Works with held notes too: a new right-hand
    note over a sustained bass raises its own bands.
    """
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=ONSET_HOP, n_mels=96, fmin=50)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)  # 0 dB = loudest point of the take
    n = db.shape[1]
    score = np.zeros(n)
    for t in range(8, n - 19):
        pre = db[:, t - 8 : t - 2].mean(axis=1)
        post = db[:, t + 6 : t + 19].min(axis=1)
        audible = post > -50
        score[t] = np.clip(post - pre - 6, 0, None)[audible].sum()
    if score.max() < 50:  # nothing that looks like a press
        return np.array([])
    peaks = librosa.util.peak_pick(score, pre_max=8, post_max=8, pre_avg=20, post_avg=20, delta=0, wait=15)
    peaks = [p for p in peaks if score[p] >= max(50, 0.15 * score.max())]
    # The score peaks a little before the attack; place the press at the steepest rise nearby.
    flux = np.r_[0, np.clip(np.diff(db, axis=1), 0, None).sum(axis=0)]
    refined = [p + int(np.argmax(flux[p : p + 16])) for p in peaks]
    return librosa.frames_to_time(np.array(refined, dtype=int), sr=SR, hop_length=ONSET_HOP)


def pitch_of(seg: np.ndarray) -> int | None:
    if len(seg) < 4096:
        return None
    f0, voiced, _ = librosa.pyin(
        seg, fmin=librosa.midi_to_hz(LOW - 2), fmax=librosa.midi_to_hz(HIGH + 2), sr=SR, frame_length=4096
    )
    f0 = f0[voiced]
    if len(f0) == 0:
        return None
    return int(round(float(np.median(librosa.hz_to_midi(f0)))))


def note_levels(seg: np.ndarray) -> np.ndarray:
    """dB level per semitone for MIDI 36..96 (one CQT bin per note)."""
    C = np.abs(librosa.cqt(seg, sr=SR, hop_length=512, fmin=librosa.midi_to_hz(LOW), n_bins=HIGH - LOW + 1))
    return librosa.amplitude_to_db(C.mean(axis=1), ref=1.0)


def analyze(path: Path, item: Item) -> Check:
    c = Check()
    y = load(path)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    peak_db = 20 * np.log10(peak) if peak > 0 else -120.0
    if peak_db > -1:
        c.fail(f"clipping or too close to it (peak {peak_db:.1f} dBFS): turn the keyboard volume down")
    elif peak_db < -40:
        c.fail(f"almost silent (peak {peak_db:.1f} dBFS): check the cable/input or turn the volume up")
        return c
    else:
        c.good(f"level ok (peak {peak_db:.1f} dBFS)")

    onsets = find_onsets(y)
    c.onsets = [float(t) for t in onsets]
    n_exp = len(item.events)
    if len(onsets) != n_exp:
        c.fail(f"heard {len(onsets)} key press(es), expected {n_exp}")
        if len(onsets) < n_exp:
            return c
        if n_exp > 1:
            return c  # can't align a sequence with extra presses
        onsets = onsets[:1]  # single event: judge the first press anyway
    else:
        c.good(f"{n_exp} key press(es) detected")

    bounds = list(onsets) + [len(y) / SR]
    wrong: list[str] = []
    for i, ev in enumerate(item.events):
        a = int((bounds[i] + 0.04) * SR)
        b = int(min(bounds[i + 1] - 0.01, bounds[i] + 0.6) * SR)
        seg = y[a:b]
        if len(ev) == 1:
            p = pitch_of(seg)
            if p != ev[0]:
                heard = name(p) if p is not None else "no clear pitch"
                octave = p is not None and (p - ev[0]) % 12 == 0
                wrong.append(f"#{i + 1}: expected {name(ev[0])}, heard {heard}" + (" (octave error)" if octave else ""))
        else:
            if len(seg) < 2048:
                wrong.append(f"#{i + 1}: too short to analyse")
                continue
            lv = note_levels(seg)
            top = lv.max()
            weak = [n for n in ev if lv[n - LOW] < top - 25]
            if weak:
                strongest = [name(LOW + int(k)) for k in np.argsort(lv)[::-1][:4]]
                wrong.append(f"#{i + 1}: {', '.join(name(n) for n in weak)} not heard (strongest: {' '.join(strongest)})")
    if wrong:
        for w in wrong[:6]:
            c.fail(w)
        if len(wrong) > 6:
            c.fail(f"... and {len(wrong) - 6} more")
    else:
        c.good("notes match")
    return c


# ------------------------------------------------------------------------- recording

def record(path: Path, seconds: float, device: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(SR), "-c", "2", "-d", str(int(np.ceil(seconds))), str(path)]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE)
    time.sleep(0.3)  # let the device open before telling the user to play
    print("    ● REC: play now", flush=True)
    _, err = proc.communicate()
    if proc.returncode != 0:
        print(f"    arecord failed: {err.decode().strip()}")
        return False
    return True


def play(path: Path) -> None:
    subprocess.run(["aplay", "-q", str(path)], check=False)


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def run_items(items: list[Item], folder: Path, device: str, redo: bool) -> None:
    done = 0
    for idx, item in enumerate(items, 1):
        wav = folder / f"{item.file}.wav"
        if wav.exists() and not redo:
            if analyze(wav, item).ok:
                done += 1
                continue
            print(f"\n{item.file}: existing take fails its check, recording again.")

        while True:
            print(f"\n[{idx}/{len(items)}] {item.prompt}")
            cmd = ask("    Enter = record, s = skip, q = quit > ")
            if cmd == "q":
                print(f"\nStopped. {done} take(s) ok so far. Run the same command again to continue.")
                return
            if cmd == "s":
                wav.unlink(missing_ok=True)
                break
            if not record(wav, item.seconds, device):
                return
            res = analyze(wav, item)
            print("\n".join(res.lines))
            if res.ok:
                save_labels(folder, item, res)
                done += 1
                nxt = ask("    ok. Enter = next, r = redo, p = play back > ")
                while nxt == "p":
                    play(wav)
                    nxt = ask("    Enter = next, r = redo, p = play back > ")
                if nxt != "r":
                    break
            else:
                nxt = ask("    r = retry (default), k = keep anyway, p = play back, s = skip > ")
                while nxt == "p":
                    play(wav)
                    nxt = ask("    r = retry, k = keep anyway, p = play back, s = skip > ")
                if nxt == "k":
                    save_labels(folder, item, res)
                    break
                if nxt == "s":
                    wav.unlink(missing_ok=True)
                    break
    print(f"\nFinished: {done}/{len(items)} takes pass their checks.")


def save_labels(folder: Path, item: Item, res: Check) -> None:
    """Test takes get a label file: the detected onset of each expected event."""
    if folder.name != "test" or len(res.onsets) != len(item.events):
        return
    labels = [{"onset": round(t, 4), "notes": ev} for t, ev in zip(res.onsets, item.events)]
    (folder / f"{item.file}.json").write_text(json.dumps(labels, indent=1))


# ------------------------------------------------------------------------- commands

def cmd_level(device: str) -> None:
    print(
        "Level check. Settings on the keyboard: Piano voice, Styles OFF, no rhythm.\n"
        "When recording starts, play a loud low chord with both hands (e.g. C2+C3 and C4+E4+G4)."
    )
    path = REC / "level_check.wav"
    while True:
        if ask("\nEnter = record 4 s, q = done > ") == "q":
            break
        if not record(path, 4, device):
            return
        y = load(path)
        peak = float(np.abs(y).max())
        db = 20 * np.log10(peak) if peak > 0 else -120
        bar = "#" * max(0, int((db + 60) / 60 * 40))
        print(f"    peak {db:6.1f} dBFS |{bar:<40}|")
        if db > -1:
            print("    ✗ clipping: turn the keyboard volume down (or the input gain in sound settings)")
        elif db < -24:
            print("    ✗ too quiet: turn the keyboard volume up (or the input gain)")
        elif db > -4:
            print("    ~ a bit hot: one step quieter leaves headroom")
        else:
            print("    ✓ good: keep the volume here for all recordings")
    path.unlink(missing_ok=True)


def cmd_check(rec: Path) -> None:
    for folder, items in (("calibration", calibration_items()), ("test", test_items())):
        ok = missing = 0
        bad: list[str] = []
        for item in items:
            wav = rec / folder / f"{item.file}.wav"
            if not wav.exists():
                missing += 1
                continue
            res = analyze(wav, item)
            if res.ok:
                ok += 1
            else:
                bad.append(f"{item.file}:\n" + "\n".join(l for l in res.lines if "✗" in l))
        print(f"\n{folder}: {ok}/{len(items)} ok, {len(bad)} failing, {missing} missing")
        for b in bad:
            print("  " + b.replace("\n", "\n  "))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["level", "calibrate", "test", "check"])
    ap.add_argument("--device", default="default", help="arecord device (default: system input)")
    ap.add_argument("--redo", action="store_true", help="record again even if a take already passes")
    ap.add_argument("--recordings", type=Path, default=REC)
    args = ap.parse_args()

    if args.step == "level":
        cmd_level(args.device)
    elif args.step == "calibrate":
        print("Calibration: 61 keys, lowest (leftmost) to highest. Piano voice, Styles off, same volume as the level check.")
        run_items(calibration_items(), args.recordings / "calibration", args.device, args.redo)
    elif args.step == "test":
        run_items(test_items(), args.recordings / "test", args.device, args.redo)
    else:
        cmd_check(args.recordings)


if __name__ == "__main__":
    sys.exit(main())
