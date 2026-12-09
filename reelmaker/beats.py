"""Beat maker + music library - royalty-free music for every reel, made on your own PC.

generate() writes a full song (intro -> build-up -> DROP -> break -> build -> drop ...) in one of five styles:
    phonk  - drift/car edits: cowbell melody, distorted 808 slides, hard kick and clap
    trap   - dark bells, rolling hi-hats, long 808s, half-time snare
    house  - four-on-the-floor, offbeat bass, chord stabs, sidechain pump
    epic   - cinematic: big drums, low string ostinato, brass hits, huge impact on the drop
    lofi   - chill: dusty electric piano 7th chords, swung boom-bap drums, vinyl crackle
Every song is built so the montage planner (hype.py) finds clear drops to cut the edit around.

Also: a music library folder (music/), and downloading the sound of a link (YouTube / TikTok sound) with yt-dlp.
"""

from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path

import numpy as np

from .utils import APP_DIR, WORK_DIR, PipelineError, ffmpeg, find_tool, log, python_exe, run

AGENT = "Director"
SR = 44100
MUSIC_DIR = APP_DIR / "music"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".webm"}

STYLES = {
    #        bpm range     tonic choices (midi)   label (Danish UI)
    "phonk": {"bpm": (128, 142), "keys": [49, 50, 53, 54], "label": "Phonk", "desc": "Bil-edits: cowbell, 808 og hårde trommer"},
    "trap":  {"bpm": (138, 150), "keys": [48, 50, 51, 53], "label": "Trap", "desc": "Mørke klokker, rullende hi-hats, dyb bas"},
    "house": {"bpm": (122, 126), "keys": [45, 47, 48, 50], "label": "House", "desc": "Dansabel, glad energi, pumpende bas"},
    "epic":  {"bpm": (94, 104), "keys": [45, 46, 48, 50], "label": "Episk", "desc": "Filmisk: store trommer, strygere, brass"},
    "lofi":  {"bpm": (80, 88), "keys": [48, 50, 51, 53], "label": "Lofi", "desc": "Rolig: varmt klaver, bløde trommer"},
}
MINOR = [0, 2, 3, 5, 7, 8, 10]
PROGRESSIONS = {"phonk": [0, 8, 10, 7], "trap": [0, 8, 3, 10], "house": [0, 8, 3, 10], "epic": [0, 8, 3, 10],
                "lofi": [0, 5, 10, 3]}


# --------------------------------------------------------------------------- dsp helpers

def _freq(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _fft_filter(x: np.ndarray, lo: float | None = None, hi: float | None = None, order: int = 2) -> np.ndarray:
    """Zero-phase band filter via FFT (smooth Butterworth-like magnitude). lo = highpass, hi = lowpass (Hz)."""
    n = len(x)
    if n < 8:
        return x
    size = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x, size, axis=0)
    f = np.fft.rfftfreq(size, 1 / SR)
    gain = np.ones_like(f)
    if hi:
        gain *= 1.0 / np.sqrt(1.0 + (f / hi) ** (2 * order))
    if lo:
        gain *= 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** (2 * order))
    if spec.ndim == 2:
        gain = gain[:, None]
    return np.fft.irfft(spec * gain, size, axis=0)[:n].astype(np.float32)


def _env(n: int, attack: float, decay: float, sustain: float = 0.0, release: float = 0.0) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = sustain + (1 - sustain) * np.exp(-np.maximum(0, t - attack) / max(decay, 1e-4))
    e = a * d
    if release > 0:
        r = int(release * SR)
        if 0 < r < n:
            e[-r:] *= np.linspace(1, 0, r) ** 2
    return e.astype(np.float32)


def _saw(phase: np.ndarray) -> np.ndarray:
    return (2.0 * (phase % 1.0) - 1.0).astype(np.float32)


def _square(phase: np.ndarray) -> np.ndarray:
    return np.where((phase % 1.0) < 0.5, 1.0, -1.0).astype(np.float32)


def _reverb(x: np.ndarray, seconds: float = 1.6, seed: int = 7) -> np.ndarray:
    """Cheap stereo reverb: FFT convolution with decaying noise."""
    rng = np.random.default_rng(seed)
    n_ir = int(seconds * SR)
    t = np.arange(n_ir) / SR
    ir = rng.standard_normal((n_ir, 2)).astype(np.float32) * np.exp(-t / (seconds / 5))[:, None]
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
    ir = _fft_filter(ir, lo=200, hi=7000)
    ir /= np.sqrt((ir ** 2).sum(axis=0, keepdims=True)) + 1e-9
    size = 1 << (len(x) + n_ir - 1).bit_length()
    X = np.fft.rfft(x, size, axis=0)
    out = np.fft.irfft(X * np.fft.rfft(ir, size, axis=0), size, axis=0)[: len(x)]
    return out.astype(np.float32)


def _stereo(mono: np.ndarray, width: float = 0.0, pan: float = 0.0) -> np.ndarray:
    """Mono -> stereo with optional Haas widening (width 0-1) and pan (-1 left .. 1 right)."""
    left, right = mono.copy(), mono.copy()
    if width > 0:
        d = int(0.004 * SR + 0.010 * SR * width)
        right = np.concatenate([np.zeros(d, np.float32), mono[:-d]]) if d < len(mono) else right
    gl, gr = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
    return np.stack([left * gl * 1.414, right * gr * 1.414], axis=1)


def _add(buf: np.ndarray, snd: np.ndarray, at: float, gain: float = 1.0) -> None:
    a = int(round(at * SR))
    if a >= len(buf) or a + len(snd) <= 0:
        return
    s0 = max(0, -a)
    a = max(0, a)
    b = min(len(buf), a + len(snd) - s0)
    buf[a:b] += snd[s0:s0 + (b - a)] * gain


# --------------------------------------------------------------------------- instruments

def kick(hard: float = 1.0, seed: int = 0) -> np.ndarray:
    n = int(0.55 * SR)
    t = np.arange(n) / SR
    f = 46 + 120 * np.exp(-t / 0.028)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.26 + 0.12 * hard))
    rng = np.random.default_rng(seed)
    click = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=2500) * np.exp(-t / 0.004) * 0.35
    y = np.tanh((1.3 + 1.2 * hard) * (body + click))
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def snare(tone: float = 190, decay: float = 0.14, seed: int = 1) -> np.ndarray:
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    noise = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=1200, hi=9000) * np.exp(-t / decay)
    body = np.sin(2 * np.pi * tone * t) * np.exp(-t / 0.05) * 0.8
    y = np.tanh(1.6 * (noise / (np.abs(noise).max() + 1e-9) + body))
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def clap(seed: int = 2) -> np.ndarray:
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    noise = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=900, hi=7000)
    env = np.zeros(n, np.float32)
    for k, off in enumerate((0.0, 0.011, 0.022)):
        m = t >= off
        env[m] = np.maximum(env[m], np.exp(-(t[m] - off) / (0.008 if k < 2 else 0.16)))
    y = noise * env
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def hat(open_: bool = False, seed: int = 3) -> np.ndarray:
    n = int((0.35 if open_ else 0.06) * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=7000, hi=16000) * np.exp(-t / (0.12 if open_ else 0.018))
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def tom(freq: float = 90, seed: int = 4) -> np.ndarray:
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    f = freq + freq * 0.8 * np.exp(-t / 0.05)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.35)
    rng = np.random.default_rng(seed)
    hit = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=300, hi=4000) * np.exp(-t / 0.03) * 0.4
    y = np.tanh(1.8 * (body + hit))
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def bass808(midi: float, dur: float, glide_from: float | None = None, drive: float = 2.2) -> np.ndarray:
    n = int(max(0.08, dur) * SR)
    t = np.arange(n) / SR
    f0 = _freq(midi)
    if glide_from is not None:
        f = f0 + (_freq(glide_from) - f0) * np.exp(-t / 0.06)
    else:
        f = f0 * (1 + 0.6 * np.exp(-t / 0.018))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.002, 0.9, 0.35, release=min(0.08, dur / 3))
    y = np.tanh(drive * y) / math.tanh(drive)
    return y.astype(np.float32)


def cowbell(midi: float, dur: float = 0.2) -> np.ndarray:
    """TR-808 style cowbell (two detuned squares), pitched to the note: the phonk sound."""
    n = int(max(0.12, dur + 0.1) * SR)
    t = np.arange(n) / SR
    ratio = _freq(midi) / 587.0
    y = 0.6 * _square(540 * ratio * t) + 0.4 * _square(800 * ratio * t)
    y = _fft_filter(y, lo=380 * ratio, hi=3200 * ratio) * _env(n, 0.001, 0.09 + 0.25 * min(dur, 0.3), 0.0)
    y = np.tanh(2.0 * y / (np.abs(y).max() + 1e-9))
    return y.astype(np.float32)


def bell(midi: float, dur: float = 0.6) -> np.ndarray:
    """FM bell / pluck (trap melodies)."""
    n = int((dur + 0.6) * SR)
    t = np.arange(n) / SR
    f = _freq(midi)
    idx = 3.0 * np.exp(-t / 0.15)
    y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * 3.5 * t)) * _env(n, 0.002, 0.45)
    return y.astype(np.float32)


def supersaw(midis: list[float], dur: float, cutoff: float = 3000, attack: float = 0.02,
             release: float = 0.25, voices: int = 5, seed: int = 5) -> np.ndarray:
    n = int((dur + release) * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    y = np.zeros(n, np.float32)
    for m in midis:
        f = _freq(m)
        for v in range(voices):
            det = 1 + (v - (voices - 1) / 2) * 0.006
            y += _saw(f * det * t + rng.random())
    y = _fft_filter(y, hi=cutoff, order=2)
    e = _env(n, attack, 10.0, 1.0)
    rel = int(release * SR)
    if 0 < rel < n:
        e[-rel:] *= np.linspace(1, 0, rel)
    y *= e
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def epiano(midis: list[float], dur: float, seed: int = 6) -> np.ndarray:
    """Warm electric piano (additive partials with a soft bell attack)."""
    n = int((dur + 0.8) * SR)
    t = np.arange(n) / SR
    y = np.zeros(n, np.float32)
    rng = np.random.default_rng(seed)
    for m in midis:
        f = _freq(m) * (1 + rng.uniform(-0.002, 0.002))
        y += (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.4)
              + 0.12 * np.sin(2 * np.pi * 7 * f * t) * np.exp(-t / 0.03)).astype(np.float32)
    e = _env(n, 0.004, 1.6, 0.0)
    rel = int(0.3 * SR)
    stop = int(dur * SR)
    if stop + rel < n:
        e[stop:stop + rel] *= np.linspace(1, 0, rel)
        e[stop + rel:] = 0
    y *= e
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def riser(dur: float, seed: int = 8) -> np.ndarray:
    n = max(1, int(dur * SR))
    tt = np.linspace(0, 1, n)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    # sweep by crossfading 6 band-passed copies (FFT filters are static)
    y = np.zeros(n, np.float32)
    bands = [(200, 800), (400, 1600), (800, 3200), (1500, 6000), (3000, 10000), (5000, 15000)]
    for k, (lo, hi) in enumerate(bands):
        w = np.clip(1 - np.abs(tt * (len(bands) - 1) - k), 0, 1)
        y += _fft_filter(noise, lo=lo, hi=hi) * w
    tone = np.sin(2 * np.pi * np.cumsum(180 + 1200 * tt ** 2) / SR) * 0.25
    y = (y / (np.abs(y).max() + 1e-9) + tone) * tt ** 2.2
    return y.astype(np.float32)


def impact(seed: int = 9) -> np.ndarray:
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    f = 30 + 55 * np.exp(-t / 0.12)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.7)
    rng = np.random.default_rng(seed)
    crash = _fft_filter(rng.standard_normal(n).astype(np.float32), lo=3000, hi=14000) * np.exp(-t / 0.6) * 0.25
    y = np.tanh(2.0 * sub) + crash
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def crackle(n: int, seed: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n).astype(np.float32) * 0.015
    pops = rng.random(n) < 6.0 / SR
    y[pops] += rng.uniform(-0.6, 0.6, pops.sum()).astype(np.float32)
    return _fft_filter(y, lo=800, hi=8000)


# --------------------------------------------------------------------------- song structure

def _structure(bars: int, intro: int = 4) -> list[str]:
    """Section label per bar: intro, build, drop, break, outro. Drops are 8 bars, breaks 2, builds 2."""
    out = ["intro"] * intro + ["build"] * 2
    while len(out) < bars:
        out += ["drop"] * 8
        if len(out) < bars - 4:
            out += ["break"] * 2 + ["build"] * 2
    out = out[:bars]
    if len(out) >= 10 and out[-1] == "drop":
        out[-1] = "outro"
    return out


def _chord(tonic: int, root: int, seven: bool = False) -> list[int]:
    i = MINOR.index(root % 12) if root % 12 in MINOR else 0
    notes = [MINOR[(i + k) % 7] + 12 * ((i + k) // 7) for k in ((0, 2, 4, 6) if seven else (0, 2, 4))]
    return [tonic + root - (root % 12) + n for n in notes]


def _pat(s: str) -> list[int]:
    return [i for i, ch in enumerate(s) if ch == "x"]


def generate(style: str = "phonk", duration: float = 60.0, bpm: float | None = None, seed: int | None = None,
             out: Path | None = None) -> Path:
    """Render a song to a WAV file (cached by its settings). Returns the path."""
    style = style if style in STYLES else "phonk"
    cfg = STYLES[style]
    if seed is None:
        seed = int(hashlib.sha1(f"{style}{duration}{bpm}".encode()).hexdigest()[:6], 16)
    rng = np.random.default_rng(seed)
    bpm = float(bpm or rng.integers(cfg["bpm"][0], cfg["bpm"][1] + 1))
    tonic = int(rng.choice(cfg["keys"]))
    if out is None:
        out = WORK_DIR / "beats" / f"{style}_{int(bpm)}bpm_{int(duration)}s_{seed}.wav"
    if out.exists() and out.with_suffix(".json").exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    beat = 60.0 / bpm
    bar = 4 * beat
    s16 = beat / 4
    intro = 4 if style != "lofi" else 2
    bars = int(math.ceil((duration + 2.0) / bar))
    secs = _structure(bars, intro)
    n = int((bars * bar + 2.5) * SR)
    drums = np.zeros(n, np.float32)
    bass = np.zeros(n, np.float32)
    mel = np.zeros(n, np.float32)       # mono melody / chords
    pads = np.zeros(n, np.float32)
    fx = np.zeros(n, np.float32)
    prog = PROGRESSIONS[style]
    K = kick(1.0 if style in ("phonk", "trap", "epic") else 0.6, seed)
    SN = snare(200 if style != "epic" else 160, 0.16 if style != "epic" else 0.3, seed)
    CL = clap(seed)
    HC, HO = hat(False, seed), hat(True, seed)
    swing = s16 * 0.33 if style == "lofi" else 0.0

    # melody motif for this song (16 steps, scale degrees or -1 rest)
    motif = []
    for k in range(16):
        if style == "phonk":
            motif.append(int(rng.choice([0, 0, 2, 4, 3, 6, -1, 4, 7], p=None)) if k % 2 == 0 or rng.random() < 0.55 else -1)
        elif style == "trap":
            motif.append(int(rng.choice([0, 2, 4, 7, 6, 4])) if k % 2 == 0 and rng.random() < 0.8 else -1)
        else:
            motif.append(-1)
    drops: list[float] = []

    for b, sec in enumerate(secs):
        t0 = b * bar
        root = prog[b % len(prog)]
        chord = _chord(tonic, root, seven=style == "lofi")
        full = sec in ("drop", "outro")
        if sec == "drop" and (b == 0 or secs[b - 1] != "drop"):
            drops.append(t0)
            _add(fx, impact(seed), t0, 0.55 if style != "epic" else 0.9)
            _add(drums, HO, t0, 0.5)

        # ------------------------------------------------ drums
        def steps(p: str, snd: np.ndarray, g: float, jitter: float = 0.08, lay: np.ndarray = drums) -> None:
            for i in _pat(p):
                at = t0 + i * s16 + (swing if i % 2 == 1 else 0.0)
                _add(lay, snd, at, g * (1 - jitter * rng.random()))

        if sec == "build":
            last = b + 1 < len(secs) and secs[b + 1] != "build"
            rate = 2 if not last else 4                           # 8ths, then 16ths into the drop
            per = 16 // (4 * rate) if rate <= 4 else 1
            for i in range(0, 16 if not last else 14, max(1, per)):
                g = 0.25 + 0.6 * (i / 16) * (0.6 if not last else 1.0)
                _add(drums, SN if style != "house" else CL, t0 + i * s16, g * 0.8)
            if last:
                if style in ("epic",):
                    for k in range(4):
                        _add(drums, tom(70 + 15 * k, seed + k), t0 + (12 + k * 0.5) * s16, 0.6)
                # the classic drop gap: last half-beat silent
            if b == 0 or secs[b - 1] != "build":
                _add(fx, riser(2 * bar), t0, 0.32)
        elif full:
            if style == "phonk":
                steps("x.....x...x....." if b % 2 == 0 else "x.....x.x...x...", K, 1.0, 0.03)
                steps("....x.......x...", CL, 0.85)
                steps("....x.......x...", SN, 0.35)
                steps("x.x.x.x.x.x.x.x." if b % 4 != 3 else "x.x.x.x.x.x.xxxx", HC, 0.32)
            elif style == "trap":
                steps("x.......x.x....." if b % 2 == 0 else "x......x..x.....", K, 1.0, 0.03)
                steps("........x.......", SN, 0.9)
                steps("........x.......", CL, 0.5)
                hp = "x.x.x.x.x.x.x.x." if b % 2 == 0 else "x.x.xxx.x.x.xxxx"
                steps(hp, HC, 0.3)
                if b % 4 == 3:            # triplet roll in the last beat
                    for k in range(6):
                        _add(drums, HC, t0 + 12 * s16 + k * beat / 6, 0.22 + 0.04 * k)
            elif style == "house":
                steps("x...x...x...x...", K, 1.0, 0.02)
                steps("....x.......x...", CL, 0.8)
                steps("..x...x...x...x.", HO, 0.28)
                steps("xxxxxxxxxxxxxxxx", HC, 0.12, 0.4)
            elif style == "epic":
                steps("x.....x.x.......", K, 1.0, 0.02)
                steps("x.......x.......", tom(62, seed), 0.6)
                steps("........x.......", SN, 0.9)
                if b % 2 == 1:
                    steps("..........x.x.xx", tom(95, seed + 1), 0.4)
            else:  # lofi
                steps("x......x..x.....", K, 0.8)
                steps("....x.......x...", SN, 0.6)
                steps("x.x.x.x.x.x.x.x.", HC, 0.18, 0.3)
        elif sec == "intro" and style in ("house", "lofi") and b >= intro // 2:
            steps("x.x.x.x.x.x.x.x.", HC, 0.12, 0.3)

        # ------------------------------------------------ bass (only in drops: that's what makes them drops)
        if full:
            r = tonic - 24 + root if style != "house" else tonic - 12 + root
            if style in ("phonk", "trap"):
                hits = [(0, 6), (6, 4), (10, 6)] if style == "phonk" else [(0, 8), (8, 2), (10, 6)]
                prev = None
                for k, (st, ln) in enumerate(hits):
                    note = r + (12 if (style == "phonk" and k == 2 and b % 2 == 1) else 0)
                    _add(bass, bass808(note, ln * s16 + 0.05, glide_from=prev if k > 0 else None,
                                       drive=3.0 if style == "phonk" else 2.0), t0 + st * s16, 0.9)
                    prev = note
            elif style == "house":
                for i in _pat("..x...x...x...x."):
                    nb = int(0.18 * SR)
                    tt = np.arange(nb) / SR
                    f = _freq(r)
                    sb = _fft_filter(_saw(f * tt) + 0.5 * _square(f * 0.5 * tt), hi=700) * _env(nb, 0.003, 0.08, 0.3, 0.04)
                    _add(bass, sb, t0 + i * s16, 0.8)
            elif style == "epic":
                for i in range(0, 16, 2):           # string ostinato in 8ths
                    nb = int(s16 * 2 * SR)
                    tt = np.arange(nb) / SR
                    f = _freq(r + 12)
                    sb = _fft_filter(_saw(f * tt) + _saw(f * 1.004 * tt), hi=1400) * _env(nb, 0.01, 0.2, 0.5, 0.03)
                    _add(bass, sb, t0 + i * s16, 0.55)
                _add(bass, bass808(r, bar * 0.95, drive=1.4), t0, 0.7)
            else:
                for st in (0, 8):
                    _add(bass, bass808(r + 12, 6 * s16, drive=1.1), t0 + st * s16 + swing * 0, 0.55)

        # ------------------------------------------------ melody / chords
        if style == "phonk":
            if sec != "build" or b % 2 == 0:
                for i, d in enumerate(motif):
                    if d < 0:
                        continue
                    note = tonic + 12 + MINOR[d % 7] + 12 * (d // 7) + (root if b % 4 in (1, 2) and d == 0 else 0)
                    _add(mel, cowbell(note, s16 * 1.6), t0 + i * s16, 0.55 if full else 0.4)
            if sec in ("break", "intro"):
                _add(pads, supersaw([n + 12 for n in chord], bar, cutoff=1200, attack=0.3, release=0.4, seed=seed), t0, 0.25)
        elif style == "trap":
            for i, d in enumerate(motif):
                if d < 0:
                    continue
                note = tonic + 24 + MINOR[d % 7] + 12 * (d // 7)
                _add(mel, bell(note, s16 * 2), t0 + i * s16, 0.42)
            _add(pads, supersaw([n + 12 for n in chord], bar, cutoff=900, attack=0.4, release=0.5, voices=3, seed=seed), t0, 0.22)
        elif style == "house":
            stab = supersaw([n + 12 for n in chord], s16 * 1.5, cutoff=4200 if full else 1500, attack=0.003, release=0.06, seed=seed)
            for i in _pat("x..x..x...x..x.." if full else "x.......x......."):
                _add(mel, stab, t0 + i * s16, 0.45)
            if sec in ("break", "intro", "build"):
                _add(pads, supersaw([n + 12 for n in chord], bar, cutoff=2000, attack=0.5, release=0.5, seed=seed), t0, 0.3)
        elif style == "epic":
            _add(pads, supersaw([n for n in chord] + [chord[0] - 12], bar, cutoff=1600 if full else 900,
                                attack=0.25, release=0.6, seed=seed), t0, 0.45)
            if full:
                brass = supersaw([chord[0], chord[1], chord[2]], beat * 1.5, cutoff=2600, attack=0.03, release=0.3, voices=3, seed=seed)
                _add(mel, brass, t0, 0.55)
                if b % 2 == 1:
                    _add(mel, brass, t0 + 2.5 * beat, 0.4)
        else:  # lofi
            keys = epiano([n + 12 for n in chord], bar * 0.92, seed + b)
            _add(mel, keys, t0, 0.5)
            if full and b % 2 == 1:
                _add(mel, epiano([chord[2] + 24], beat, seed + 100 + b), t0 + 2.5 * beat + swing, 0.25)

    # ------------------------------------------------ mix
    # intro / break / build: melody lowpassed ("filtered intro"), opens in the drops
    sec_env = np.zeros(n, np.float32)
    for b, sec in enumerate(secs):
        a0, a1 = int(b * bar * SR), int((b + 1) * bar * SR)
        sec_env[a0:a1] = 1.0 if sec in ("drop", "outro") else 0.0
    k = int(0.03 * SR)
    sec_env = np.convolve(sec_env, np.ones(k) / k, mode="same").astype(np.float32)
    if style in ("phonk", "trap", "house"):
        dark = _fft_filter(mel, hi=900)
        mel = dark * (1 - sec_env) + mel * sec_env
    if style == "house":   # sidechain pump on chords and pads
        pump = np.ones(n, np.float32)
        tt = np.arange(int(beat * SR)) / SR
        shape = (1 - 0.65 * np.exp(-tt / 0.09)).astype(np.float32)
        for b, sec in enumerate(secs):
            if sec in ("drop", "outro"):
                for q in range(4):
                    a = int((b * bar + q * beat) * SR)
                    pump[a:a + len(shape)] = shape[: max(0, min(len(shape), n - a))]
        mel *= pump
        pads *= pump
    melody_st = _stereo(mel, width=0.6) + 0.22 * _reverb(np.stack([mel, mel], 1), 1.4, seed)
    pads_st = _stereo(pads, width=1.0) + 0.3 * _reverb(np.stack([pads, pads], 1), 2.2, seed + 1)
    drums_st = _stereo(drums) + (0.12 if style in ("epic", "lofi") else 0.05) * _reverb(np.stack([drums, drums], 1), 1.2, seed + 2)
    mix = (drums_st * 0.8 + _stereo(_fft_filter(bass, hi=4000)) * 0.75 + melody_st * 0.55 + pads_st * 0.45
           + _stereo(fx, width=0.4) * 0.6)
    if style == "lofi":
        mix = _fft_filter(mix, hi=5500) + _stereo(crackle(n, seed), width=1.0)
    mix = _fft_filter(mix, lo=28)
    # fade out the tail
    end = int((bars * bar + 1.2) * SR)
    mix[end:] = 0
    fo = int(1.2 * SR)
    mix[end - fo:end] *= np.linspace(1, 0, fo)[:, None] ** 1.5
    mix = np.tanh(1.25 * mix / (np.percentile(np.abs(mix), 99.9) + 1e-9)) / math.tanh(1.25)
    mix *= 0.89 / (np.abs(mix).max() + 1e-9)
    data = (mix * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())
    meta = {"style": style, "bpm": bpm, "key_midi": tonic, "drops": [round(d, 3) for d in drops],
            "duration": round(len(mix) / SR, 2), "seed": seed}
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    log(AGENT, f"Made a {cfg['label']} beat: {bpm:.0f} BPM, {meta['duration']:.0f}s, drops at "
               + ", ".join(f"{d:.1f}s" for d in drops[:3]))
    return out


# --------------------------------------------------------------------------- library + links

def library() -> list[dict]:
    """Songs in the music/ folder (and beats made earlier), newest first."""
    MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for folder, kind in ((MUSIC_DIR, "library"), (WORK_DIR / "music-links", "link"), (WORK_DIR / "beats", "beat")):
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.suffix.lower() in AUDIO_EXT and p.is_file():
                items.append({"path": str(p), "name": p.stem.replace("_", " "), "kind": kind,
                              "time": p.stat().st_mtime})
    items.sort(key=lambda x: -x["time"])
    return items[:80]


def download_audio(url: str) -> Path:
    """The sound of a link (YouTube, TikTok sound, SoundCloud ...) as an audio file, via yt-dlp."""
    import importlib.util
    dest = WORK_DIR / "music-links"
    dest.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(url.strip().encode()).hexdigest()[:10]
    for p in dest.glob(f"*_{key}.*"):
        if p.suffix.lower() in AUDIO_EXT:
            return p
    if importlib.util.find_spec("yt_dlp") is not None:
        cmd = [python_exe(), "-m", "yt_dlp"]
    elif find_tool("yt-dlp"):
        cmd = [find_tool("yt-dlp")]
    else:
        raise PipelineError("yt-dlp is not installed. Run setup.bat.")
    cmd += ["-f", "ba/b", "-x", "--audio-format", "m4a", "--no-playlist", "--restrict-filenames", "--no-progress",
            "--no-warnings", "-o", str(dest / f"%(title).50B_{key}.%(ext)s"), "--print", "after_move:filepath"]
    ff = find_tool("ffmpeg")
    if ff:
        cmd += ["--ffmpeg-location", str(Path(ff).parent)]
    log(AGENT, f"Downloading the sound from {url}")
    proc = run(cmd + [url.strip()], what="music download", timeout=900)
    for ln in reversed([x.strip() for x in (proc.stdout or "").splitlines() if x.strip()]):
        if Path(ln).exists():
            return Path(ln)
    hits = [p for p in dest.glob(f"*_{key}.*") if p.suffix.lower() in AUDIO_EXT]
    if hits:
        return hits[0]
    raise PipelineError("The download finished but no audio file was found.")


def resolve_music(spec: str | Path | None, duration: float = 60.0) -> Path | None:
    """--music value -> a local file: a path, a link (downloaded), or beat:<style> (generated)."""
    if not spec:
        return None
    s = str(spec).strip().strip('"')
    if s.lower().startswith("beat:"):
        style = s.split(":", 1)[1].strip().lower() or "phonk"
        return generate(style, max(30.0, duration + 6.0))
    if s.lower().startswith(("http://", "https://")):
        return download_audio(s)
    p = Path(s).expanduser()
    if not p.exists():
        raise PipelineError(f"Music file not found: {p}")
    return p.resolve()


def preview_mp3(src: Path, out: Path, seconds: float = 20.0, start: float = 0.0) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", src, "-t", f"{seconds:.1f}",
         "-ac", "2", "-b:a", "160k", out], what="music preview")
    return out
