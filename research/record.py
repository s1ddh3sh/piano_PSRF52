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
    #: What to show on each key in the diagram (default: ● on every note played).
    marks: dict[int, str] | None = None
    #: Extra instruction lines printed under the diagram.
    steps: list[str] = field(default_factory=list)
    #: Seconds between steps when previewing with "h".
    pace: float = 1.0


FINDING_KEYS = """\
How to find keys: every C is the white key just LEFT of a group of 2 black keys.
Your keyboard has 6 Cs. From the left: C2 (the very first key), C3, C4 (= middle C), C5, C6, C7 (the very last key).
The diagram shows the part of the keyboard you need; the keys to press are highlighted, and each C is labelled.
"""

# C position: right thumb on middle C, one finger per white key up to G.
C_POSITION = {60: "1", 62: "2", 64: "3", 65: "4", 67: "5"}


def test_items() -> list[Item]:
    items: list[Item] = []
    # Single notes spread over the whole range, white and black keys (a fresh take, not the calibration).
    for m in [36, 39, 43, 47, 50, 54, 57, 60, 61, 64, 68, 71, 74, 78, 81, 85, 88, 92, 96]:
        items.append(Item(f"single_{m}", f"Play the highlighted key once ({key_hint(m)}), hold ~1 s", [[m]], 2.5))
    # Triads: root position and inversions, low to high.
    triads = {
        "C3": [48, 52, 55], "F3": [53, 57, 60], "G3": [55, 59, 62], "Am3": [57, 60, 64],
        "C4": [60, 64, 67], "C4_inv1": [64, 67, 72], "C4_inv2": [67, 72, 76],
        "Dm4": [62, 65, 69], "G4": [67, 71, 74], "F5": [77, 81, 84],
    }
    for label, notes in triads.items():
        items.append(Item(
            f"triad_{label}",
            "Chord: press the 3 highlighted keys at the SAME time, hold ~1 s, release",
            [notes], 2.5,
            steps=["Tip: one hand, thumb + middle finger + pinky. Place the fingers first, then press together."],
        ))
    # Melody: Ode to Joy (Beethoven), right hand in C position.
    melody = [64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62]
    items.append(Item(
        "melody_ode",
        "Melody (right hand). Press h first to hear how it goes.",
        [[n] for n in melody], 22.0,
        marks=C_POSITION,
        steps=[
            "Put your right THUMB on middle C (labelled C4) and one finger on each white key after it:",
            "thumb = 1, pointer = 2, middle = 3, ring = 4, pinky = 5. The numbers on the keys are the fingers.",
            "",
            "Play these fingers, one after another:",
            "    " + "  ".join(C_POSITION[n] for n in melody),
            "",
            "About one note per second. Slower is fine. For a repeated number, lift the finger and press again.",
        ],
    ))
    # Two hands: right hand walks up in C position, left hand adds a low note on some steps.
    hands = [[48, 60], [62], [64], [43, 65], [67], [48, 60]]
    items.append(Item(
        "twohand_simple",
        "Two hands. Press h first to hear how it goes.",
        hands, 16.0,
        marks={**C_POSITION, 48: "L", 43: "L"},
        steps=[
            "Right hand: same place as the melody (thumb on C4, fingers 1-5). Left hand plays the keys marked L.",
            "",
            "  step 1:  left C3   +  right finger 1   (together)",
            "  step 2:               right finger 2",
            "  step 3:               right finger 3",
            "  step 4:  left G2   +  right finger 4   (together)",
            "  step 5:               right finger 5",
            "  step 6:  left C3   +  right finger 1   (together)",
            "",
            "About one step per second. Slower is fine.",
        ],
    ))
    return items


# ------------------------------------------------------------------------- display

def is_black(m: int) -> bool:
    return m % 12 in (1, 3, 6, 8, 10)


def diagram(marks: dict[int, str]) -> str:
    """Text picture of the keyboard section around `marks`, highlighted keys showing their mark."""
    use_color = sys.stdout.isatty()
    hi_on, hi_off = ("\033[30;42m", "\033[0m") if use_color else ("", "")
    start = max(LOW, min(marks) - min(marks) % 12)
    end = min(HIGH, max(marks) + 11 - max(marks) % 12)
    if end - start < 11:  # e.g. only the top C7: show the octave below for orientation
        start = max(LOW, start - 12)
    whites = [n for n in range(start, end + 1) if not is_black(n)]
    width = 3 * len(whites) + 1
    # Each cell: (text, highlighted)
    rows = [[(" ", False)] * width for _ in range(4)]
    for i, w in enumerate(whites):
        for r in range(4):
            rows[r][3 * i] = ("│", False)
        mark = marks.get(w)
        rows[2][3 * i + 1] = (mark or " ", mark is not None)
        rows[2][3 * i + 2] = (" ", mark is not None)
        rows[3][3 * i + 1] = (NAMES[w % 12], False)
    for r in range(4):
        rows[r][width - 1] = ("│", False)
    # Black keys last: they sit across the line between two white keys.
    for i, w in enumerate(whites):
        b = w + 1
        if is_black(b) and b <= end:
            bm = marks.get(b)
            for r in (0, 1):
                rows[r][3 * i + 2] = ("█" if bm is None else (bm if r == 1 else " "), bm is not None)
                rows[r][3 * i + 3] = ("█" if bm is None else " ", bm is not None)

    def render(row: list[tuple[str, bool]]) -> str:
        out = []
        for ch, hl in row:
            out.append(f"{hi_on}{ch}{hi_off}" if hl and use_color else ch)
        return "".join(out)

    lines = ["    " + render(r) for r in rows]
    labels = [" "] * width
    for i, w in enumerate(whites):
        if w % 12 == 0:
            for j, ch in enumerate(name(w)):
                labels[3 * i + 1 + j] = ch
    lines.append("    " + "".join(labels).rstrip() + ("   (C4 = middle C)" if start <= 60 <= end else ""))
    return "\n".join(lines)


def synth(item: Item) -> np.ndarray:
    """Simple piano-like rendering of an item, for 'hear it first'."""
    def tone(m: int, dur: float) -> np.ndarray:
        f = 440 * 2 ** ((m - 69) / 12)
        t = np.arange(int(SR * dur)) / SR
        y = sum((0.5 ** (h - 1)) * np.sin(2 * np.pi * f * h * t) for h in range(1, 6) if f * h < SR / 2)
        env = np.exp(-2.5 * t) * np.minimum(1, t / 0.005) * np.minimum(1, (dur - t) / 0.05)
        return y * env

    gap = item.pace if len(item.events) > 1 else 1.0
    y = np.zeros(int(SR * (gap * len(item.events) + 1.0)))
    for i, ev in enumerate(item.events):
        s = int(i * gap * SR)
        seg = sum(tone(n, gap * 0.95) for n in ev) * 0.2
        y[s : s + len(seg)] += seg
    return (0.7 * y / max(np.abs(y).max(), 1e-9)).astype(np.float32)


def preview(item: Item, folder: Path) -> None:
    path = folder / "_preview.wav"
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(path, synth(item), SR)
    play(path)
    path.unlink(missing_ok=True)


def calibration_items() -> list[Item]:
    return [
        Item(str(m), f"Press the highlighted key ({key_hint(m)}), hold ~1 s, release", [[m]], 2.5)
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
STARTUP_TRIM = 0.25  # seconds cut from the start of every take (device-open pop)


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


def pitch_of(seg: np.ndarray, lo: int, hi: int) -> int | None:
    """Median pyin pitch (MIDI) of a segment, searching between MIDI notes lo and hi."""
    if len(seg) < 4096:
        return None
    f0, voiced, _ = librosa.pyin(
        seg,
        fmin=librosa.midi_to_hz(lo),
        fmax=librosa.midi_to_hz(hi),
        sr=SR,
        frame_length=4096,
    )
    f0 = f0[voiced]
    if len(f0) == 0:
        return None
    return int(round(float(np.median(librosa.hz_to_midi(f0)))))


def heard_pitch(seg: np.ndarray, expected: int) -> int | None:
    """Pitch of a single note, checked two ways; returns `expected` if either agrees.

    1. Near the expected key (one octave window): a full-range search mistakes mic noise and
       rumble for low notes (e.g. C2) and can halve the pitch (E3 for E4).
    2. Full keyboard range: the narrow search sometimes finds no clear pitch on low notes.
    A slip to a neighbouring key fails both, so it's still caught.
    """
    lo = max(LOW - 1, expected - 6)
    hi = min(HIGH + 1, lo + 12)  # pyin needs about an octave; shift it inside the keyboard
    near = pitch_of(seg, hi - 12, hi)
    if near == expected:
        return near
    wide = pitch_of(seg, LOW - 2, HIGH + 2)
    if wide == expected:
        return wide
    return near if near is not None else wide


_RISE_N = 8192
_RISE_WIN = np.hanning(_RISE_N)
_RISE_FREQS = np.fft.rfftfreq(_RISE_N, 1 / SR)


def _spectrum(seg: np.ndarray) -> np.ndarray:
    seg = np.pad(seg[:_RISE_N], (0, max(0, _RISE_N - len(seg))))
    return np.abs(np.fft.rfft(seg * _RISE_WIN))


def _comb_rise(before: np.ndarray, after: np.ndarray, m: int, harmonics: int = 5) -> float:
    """Mean dB increase over a note's first harmonics. Overtones matter: a laptop mic barely
    picks up the fundamental of low notes, but their overtones come through clearly."""
    f0 = 440 * 2 ** ((m - 69) / 12)
    rises = []
    for h in range(1, harmonics + 1):
        band = (_RISE_FREQS >= f0 * h * 2 ** (-0.4 / 12)) & (_RISE_FREQS < f0 * h * 2 ** (0.4 / 12))
        if not band.any():
            continue
        rises.append(20 * np.log10((after[band].max() + 1e-9) / (before[band].max() + 1e-9)))
    return float(np.mean(rises)) if rises else 0.0


def check_new_note(before: np.ndarray, after: np.ndarray, n: int) -> str | None:
    """None if note n clearly started between `before` and `after`, else a message.

    It must get louder by at least 6 dB, and by more than the keys a semitone or two away,
    so pressing a neighbouring key by mistake is caught.
    """
    if len(before) < 1024 or len(after) < 1024:
        return f"{name(n)}: too close to the previous note to check"
    sb, sa = _spectrum(before), _spectrum(after)
    rise = {m: _comb_rise(sb, sa, m) for m in range(n - 2, n + 3)}
    neighbours = max(v for m, v in rise.items() if m != n)
    if rise[n] < 6:
        return f"{name(n)} not heard as a new note"
    if rise[n] < neighbours - 3:
        best = max(rise, key=lambda m: rise[m])
        return f"expected {name(n)}, heard {name(best)}"
    return None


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
        if len(item.events) > 1:
            # Sequences: earlier notes may still sound (held left hand, fading previous note),
            # so check which notes *started* at this press instead of which is loudest.
            t = bounds[i]
            before = y[max(0, int((t - 0.2) * SR)) : int((t - 0.02) * SR)]
            after = y[int((t + 0.04) * SR) : int((t + 0.3) * SR)]
            for n in ev:
                msg = check_new_note(before, after, n)
                if msg:
                    wrong.append(f"#{i + 1}: {msg}")
        elif len(ev) == 1:
            p = heard_pitch(seg, ev[0])
            if p != ev[0]:
                heard = name(p) if p is not None else "no clear pitch"
                wrong.append(f"#{i + 1}: expected {name(ev[0])}, heard {heard}")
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
    time.sleep(STARTUP_TRIM + 0.15)  # device open + startup pop over before the user plays
    print("    ● REC: play now", flush=True)
    _, err = proc.communicate()
    if proc.returncode != 0:
        print(f"    arecord failed: {err.decode().strip()}")
        return False
    # Many laptop/USB mics emit a full-scale pop when the device opens. Cut it off: the
    # "play now" prompt comes after it, so no playing is lost.
    y, sr = sf.read(path, dtype="int16", always_2d=True)
    sf.write(path, y[int(STARTUP_TRIM * sr) :], sr, subtype="PCM_16")
    return True


def play(path: Path) -> None:
    subprocess.run(["aplay", "-q", str(path)], check=False)


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def run_items(items: list[Item], folder: Path, device: str, redo: bool) -> None:
    passed: set[str] = set()
    for idx, item in enumerate(items, 1):
        wav = folder / f"{item.file}.wav"
        if wav.exists() and not redo:
            res = analyze(wav, item)
            if res.ok:
                save_labels(folder, item, res)  # e.g. a take that only passes after a checker fix
                passed.add(item.file)
                continue
            print(f"\n{item.file}: existing take fails its check, recording again.")

        while True:
            print(f"\n[{idx}/{len(items)}] {item.prompt}\n")
            print(diagram(item.marks or {n: "●" for ev in item.events for n in ev}))
            if item.steps:
                print("\n" + "\n".join("    " + s if s else "" for s in item.steps))
            cmd = ask("\n    Enter = record, h = hear it first, s = skip, q = quit > ")
            while cmd == "h":
                preview(item, folder)
                cmd = ask("    Enter = record, h = hear again, s = skip, q = quit > ")
            if cmd == "q":
                print(f"\nStopped. {len(passed)} take(s) ok so far. Run the same command again to continue.")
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
                passed.add(item.file)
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
    print(f"\nFinished: {len(passed)}/{len(items)} takes pass their checks.")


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
        # The first ~0.1 s is before the "play now" prompt: the room's background noise.
        noise = float(np.abs(y[: int(0.1 * SR)]).max()) or 1e-6
        above = db - 20 * np.log10(noise)
        bar = "#" * max(0, int((db + 60) / 60 * 40))
        print(f"    peak {db:6.1f} dBFS |{bar:<40}|  {above:.0f} dB above background noise")
        if db > -1:
            print("    ✗ clipping: turn the keyboard volume down (or the input gain in sound settings)")
        elif above < 15:
            print("    ✗ the keyboard is barely louder than the background noise: did you play during the recording?\n"
                  "      If so: keyboard volume up, laptop closer to its speaker, quieter room")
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
        print(FINDING_KEYS)
        run_items(test_items(), args.recordings / "test", args.device, args.redo)
    else:
        cmd_check(args.recordings)


if __name__ == "__main__":
    sys.exit(main())
