"""Edit cloner - "make my video like THIS edit".

Give it an edit you like (a file or a TikTok / Reels / Shorts link). It watches it frame by frame and writes a
TEMPLATE: every cut (to the frame), what happens in every shot (slow motion, speed ramps, zoom in/out, pans, shake,
flashes, whip/zoom transitions), the colour look and letterbox bars, the music (BPM, drops, which cuts land on the
beat), whether someone talks, and - with a Claude key - the caption style, the on-screen text and a description.

The template is then applied to YOUR footage: same cut timing, same effects in the same places, and by default the
same sound, so your reel hits exactly like the original. Templates are saved in templates/ and can be reused.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import FPS, Settings
from .utils import APP_DIR, WORK_DIR, MediaInfo, PipelineError, Stopwatch, ffmpeg, log, probe, run, slugify, tool_env, warn

AGENT = "Reference"
TEMPLATES_DIR = APP_DIR / "templates"
AW = 160                       # analysis width in pixels
MAX_SECS = 180.0
_NOWIN = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


# --------------------------------------------------------------------------- frame analysis

def _decode(info: MediaInfo, fps: int) -> tuple[np.ndarray, dict]:
    """Small grayscale frames + per-frame colour statistics, streamed from FFmpeg."""
    import cv2
    w = AW
    h = max(16, int(round(AW * info.height / max(1, info.width) / 2)) * 2)
    cmd = [ffmpeg(), "-v", "error", "-i", str(info.path), "-t", f"{MAX_SECS:.0f}", "-map", "0:V:0",
           "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=tool_env(),
                            creationflags=_NOWIN)
    size = w * h * 3
    grays, Y, S, C, warm, lb, sharp, hists = [], [], [], [], [], [], [], []
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf or len(buf) < size:
                break
            f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            grays.append(g)
            Y.append(float(g.mean()))
            S.append(float(hsv[..., 1].mean()))
            C.append(float(g.std()))
            warm.append(float(f[..., 2].mean()) - float(f[..., 0].mean()))
            rows = g.mean(axis=1)
            k = max(1, h // 8)
            lb.append(float((rows[:k] < 18).mean() + (rows[-k:] < 18).mean()) / 2)
            sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256])
            hists.append(cv2.normalize(hist, hist).flatten())
    finally:
        try:
            proc.stdout.close()
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    if not grays:
        raise PipelineError("Could not read any frames from the reference edit.")
    stats = {k: np.array(v, dtype=np.float32) for k, v in
             (("Y", Y), ("S", S), ("C", C), ("warm", warm), ("lb", lb), ("sharp", sharp))}
    stats["hist"] = np.array(hists, dtype=np.float32)
    return np.stack(grays), stats


def _hist_dist(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _cuts(gray: np.ndarray, st: dict, fps: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Frame indices where a new shot starts, and flash regions (start, end) inside or between shots."""
    n = len(gray)
    hist = st["hist"]
    hd = np.zeros(n, np.float32)
    pd = np.zeros(n, np.float32)
    for i in range(1, n):
        hd[i] = _hist_dist(hist[i - 1], hist[i])
        pd[i] = float(np.abs(gray[i].astype(np.int16) - gray[i - 1].astype(np.int16)).mean())
    # adaptive threshold: much bigger than the local level of change (fast motion is not a cut)
    k = max(3, fps // 2)
    local = np.array([np.median(hd[max(1, i - k):i + k + 1]) for i in range(n)])
    cand = [i for i in range(1, n) if hd[i] > max(0.28, 3.2 * local[i]) and pd[i] > 9.0]
    # flashes: brightness jumps up and comes back down within ~6 frames
    Y = st["Y"]
    flashes: list[tuple[int, int]] = []
    i = 1
    while i < n:
        if Y[i] - Y[i - 1] > 32:
            j = i
            while j + 1 < n and j - i < 7 and Y[j + 1] > Y[i - 1] + 18:
                j += 1
            if j - i < 7:
                flashes.append((i, j))
                i = j + 1
                continue
        i += 1
    out: list[int] = []
    in_flash = {f for a, b in flashes for f in range(a, b + 2)}
    for a, b in flashes:
        before, after = max(0, a - 1), min(n - 1, b + 1)
        if _hist_dist(hist[before], hist[after]) > 0.3:    # content changed behind the flash: a cut on the flash
            out.append(a)
    out += [c for c in cand if c not in in_flash]
    out = sorted(set(out))
    merged: list[int] = []
    for c in out:                       # a shot is at least 3 frames
        if not merged or c - merged[-1] >= 3:
            merged.append(c)
    return merged, flashes


def _motion(gray: np.ndarray, a: int, b: int) -> dict:
    """Camera motion in one shot: zoom (log-scale per frame), pan, shake, and how much the image moves."""
    import cv2
    h, w = gray.shape[1:]
    step = 1 if b - a <= 60 else 2
    scales, dxs, dys, obj = [], [], [], []
    for k in range(a + step, b, step):
        p, c = gray[k - step], gray[k]
        pts = cv2.goodFeaturesToTrack(p, maxCorners=70, qualityLevel=0.01, minDistance=5)
        if pts is None or len(pts) < 8:
            scales.append(0.0)
            dxs.append(0.0)
            dys.append(0.0)
            obj.append(float(np.abs(c.astype(np.int16) - p.astype(np.int16)).mean()) / 255)
            continue
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(p, c, pts, None, winSize=(15, 15), maxLevel=2)
        ok = ok.reshape(-1).astype(bool)
        p0, p1 = pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
        if len(p0) < 6:
            scales.append(0.0)
            dxs.append(0.0)
            dys.append(0.0)
            obj.append(0.0)
            continue
        M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None:
            M = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
        s = math.hypot(M[0, 0], M[1, 0])
        cx, cy = w / 2, h / 2
        ncx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        ncy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        pred = p0 @ M[:, :2].T + M[:, 2]
        scales.append(math.log(max(1e-3, s)) / step)
        dxs.append((ncx - cx) / w / step)
        dys.append((ncy - cy) / h / step)
        obj.append(float(np.linalg.norm(p1 - pred, axis=1).mean()) / w / step)
    if not scales:
        return {"zoom": 0.0, "pan": 0.0, "shake": 0.0, "motion": 0.0, "profile": [0.0, 0.0, 0.0],
                "zoom_in0": 0.0, "dx0": 0.0, "dx1": 0.0}
    sc, dx, dy, ob = map(np.array, (scales, dxs, dys, obj))
    mot = np.abs(dx) + np.abs(dy) + ob + np.abs(sc) * 0.5
    jit = 0.0
    if len(dx) >= 5:
        sm = np.convolve(dx, np.ones(5) / 5, mode="same")
        smy = np.convolve(dy, np.ones(5) / 5, mode="same")
        jit = float(np.std(dx - sm) + np.std(dy - smy))
    thirds = np.array_split(mot, 3) if len(mot) >= 3 else [mot, mot, mot]
    return {
        "zoom": float(sc.mean()) * FPS,                 # log-zoom per second (+ = zooming in)
        "pan": float(dx.mean()) * FPS,                  # frame widths per second (+ = camera moves right)
        "shake": jit,
        "motion": float(mot.mean()),
        "profile": [float(t.mean()) if len(t) else 0.0 for t in thirds],
        "zoom_in0": float(sc[:3].sum()),                # zoom in the first frames (zoom transition)
        "dx0": float(np.abs(dx[:2]).max()) if len(dx) else 0.0,     # whip at the start
        "dx1": float(np.abs(dx[-2:]).max()) if len(dx) else 0.0,    # whip at the end
    }


# --------------------------------------------------------------------------- Claude reads the edit

_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "vibe": {"type": "string"},
        "captions": {"type": "object", "properties": {
            "present": {"type": "boolean"},
            "style": {"type": "string", "enum": ["bold", "box", "clean", "neon", "pop", "minimal"]},
            "position": {"type": "string", "enum": ["high", "mid", "low"]},
            "color": {"type": "string"}},
            "required": ["present", "style", "position", "color"], "additionalProperties": False},
        "hook_text": {"type": "string"},
        "look": {"type": "string", "enum": ["natural", "cinematic", "vivid", "warm", "cold", "bw", "vintage", "moody"]},
        "shots": {"type": "array", "items": {"type": "object", "properties": {
            "index": {"type": "integer"},
            "content": {"type": "string"},
            "shot_size": {"type": "string", "enum": ["wide", "medium", "close"]},
            "effects": {"type": "array", "items": {"type": "string", "enum": [
                "slowmo", "speed_ramp", "fast", "zoom_in", "zoom_out", "pan", "shake", "flash", "glitch",
                "rgb_split", "blur_transition", "freeze", "black_and_white", "letterbox", "text_on_screen"]}}},
            "required": ["index", "content", "shot_size", "effects"], "additionalProperties": False}},
    },
    "required": ["summary", "vibe", "captions", "hook_text", "look", "shots"],
    "additionalProperties": False,
}

_SYSTEM = """You are a senior short-form video editor. You get still frames from a TikTok / Reels edit: one frame per
shot (the middle of the shot), in order, with the measured motion data, plus a few frames from the first second.
Describe how the edit is made so another editor can copy its style with different footage:
- summary: 2-3 sentences in Danish describing the edit (pace, effects, structure, text) for the creator.
- vibe: a few English words (e.g. "dark phonk car edit", "clean travel montage", "talking head with bold captions").
- captions: is there spoken-word caption text? Its style: bold (big white uppercase with outline), box (coloured box
  behind the active word), clean (sentence case, no outline), neon (glowing coloured text), pop (one huge word at a
  time), minimal (small, subtle). position high/mid/low on screen. color = the highlight colour as #RRGGBB.
- hook_text: the big title text shown at the start, exactly as written ("" if none).
- look: the colour grade.
- shots: for EVERY listed shot: what it shows, its shot size, and the effects you can see or that the motion data
  shows (blur/streaks = speed or a blur transition, white frame = flash, colour fringes = rgb_split, tearing = glitch,
  black bars = letterbox, duplicated/smooth slow movement = slowmo)."""


def _claude_read(info: MediaInfo, shots: list[dict], settings: Settings) -> dict | None:
    from .director import _FALLBACK_MODELS, _have_credentials
    from .montage import _frames_b64
    if settings.ai == "off" or (settings.ai == "auto" and not _have_credentials()):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    idx = list(range(len(shots)))
    if len(idx) > 40:
        idx = sorted(set(int(round(x)) for x in np.linspace(0, len(shots) - 1, 40)))
    times = [shots[i]["start"] + shots[i]["dur"] / 2 for i in idx]
    first = [0.15, 0.6, 1.2]
    imgs = _frames_b64(info.path, first + times)
    content: list[dict] = [{"type": "text", "text": "Frames from the first second (look for the hook title):"}]
    for t, img in zip(first, imgs[:3]):
        if img:
            content += [{"type": "text", "text": f"[{t:.2f}s]"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}}]
    content.append({"type": "text", "text": "One frame per shot:"})
    for i, img in zip(idx, imgs[3:]):
        s = shots[i]
        if not img:
            continue
        m = s["measured"]
        content += [{"type": "text", "text": (
            f"[shot {i}] {s['start']:.2f}-{s['start'] + s['dur']:.2f}s ({s['dur']:.2f}s) | zoom {m['zoom']:+.2f}/s, "
            f"pan {m['pan']:+.2f}/s, shake {m['shake']:.3f}, motion {m['motion']:.4f}, duplicate frames "
            f"{m['dup']:.0%}" + (", starts with a flash" if s.get("flash_in") else ""))},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}}]
    kwargs = dict(model=settings.ai_model, max_tokens=16000, system=_SYSTEM,
                  messages=[{"role": "user", "content": content}],
                  output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _SCHEMA}})
    if settings.ai_model in _FALLBACK_MODELS:
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    log(AGENT, f"Claude is studying {len(idx)} shots of the edit...")
    try:
        with anthropic.Anthropic().beta.messages.stream(**kwargs) as stream:
            resp = stream.get_final_message()
    except Exception as e:
        warn(AGENT, f"Claude unavailable ({type(e).__name__}) - using the measurements only")
        return None
    if resp.stop_reason in ("refusal", "max_tokens"):
        return None
    try:
        return json.loads("".join(b.text for b in resp.content if b.type == "text"))
    except ValueError:
        return None


# --------------------------------------------------------------------------- the analysis

def _look(st: dict) -> tuple[str, bool]:
    S, Y, warm, C = float(np.median(st["S"])), float(np.median(st["Y"])), float(np.median(st["warm"])), float(np.median(st["C"]))
    letterbox = float((st["lb"] > 0.8).mean()) > 0.5
    if S < 14:
        return "bw", letterbox
    if Y < 78 and S < 95:
        return "moody", letterbox
    if S > 125:
        return "vivid", letterbox
    if warm > 20:
        return "warm", letterbox
    if warm < -14:
        return "cold", letterbox
    if C > 62:
        return "cinematic", letterbox
    return "natural", letterbox


def _speed(m: dict, dur: float, median_motion: float) -> str:
    p0, p1, p2 = m["profile"]
    edge = (p0 + p2) / 2
    if m["dup"] > 0.33:
        return "slowmo"
    if dur >= 0.6 and median_motion > 0:
        if p0 > 2.4 * max(p2, 1e-6) and p0 > median_motion:
            return "ramp_down"
        if p2 > 2.4 * max(p0, 1e-6) and p2 > median_motion:
            return "ramp_up"
        if edge > 2.4 * max(p1, 1e-6) and edge > median_motion and dur >= 1.0:
            return "velocity"
    if median_motion > 0 and m["motion"] > 2.6 * median_motion:
        return "fast"
    return "normal"


def _framing(m: dict, size: str | None) -> str:
    z, pan = m["zoom"], m["pan"]
    if abs(z) > 0.07 and abs(z) * 2.5 >= abs(pan):
        return "push" if z > 0 else "pull"
    if abs(pan) > 0.12:
        return "pan"
    if size == "close":
        return "tight"
    if size == "medium":
        return "medium"
    return "wide"


def analyze(src: str, settings: Settings | None = None, name: str | None = None, save: bool = True) -> dict:
    """Study an edit and return (and save) its template."""
    from .fetch import resolve_input
    settings = settings or Settings()
    sw = Stopwatch()
    path = resolve_input(src, WORK_DIR / "references")
    info = probe(path)
    if not info.has_video:
        raise PipelineError("The reference has no video.")
    fps = 60 if info.fps >= 47 else 30 if info.fps >= 27 else 25 if info.fps >= 24.5 else 24
    log(AGENT, f"Studying the edit {path.name} ({info.duration:.1f}s, {info.width}x{info.height}, {info.fps:.0f} fps)...")
    gray, st = _decode(info, fps)
    n = len(gray)
    dur = n / fps
    cuts, flashes = _cuts(gray, st, fps)
    bounds = [0] + cuts + [n]
    flash_starts = {a for a, _ in flashes}
    shots: list[dict] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 1:
            continue
        m = _motion(gray, a, b)
        diffs = [float(np.abs(gray[k].astype(np.int16) - gray[k - 1].astype(np.int16)).mean()) for k in range(a + 1, b)]
        # slow motion made by repeating frames: many identical frames BETWEEN moving ones (a still image is not slowmo)
        dup = float(np.mean([d < 0.7 for d in diffs])) if len(diffs) >= 4 else 0.0
        moving = float(np.mean([d > 2.0 for d in diffs])) if len(diffs) >= 4 else 0.0
        m["dup"] = dup if (0.3 < dup < 0.85 and moving > 0.15) else 0.0
        inner = [(fa - a) / fps for fa, fb in flashes if a < fa < b - 1]
        shots.append({"start": round(a / fps, 4), "dur": round((b - a) / fps, 4), "measured": m,
                      "flash_in": a in flash_starts or any(abs(a - fa) <= 1 for fa in flash_starts),
                      "flashes": [round(x, 3) for x in inner],
                      "letterbox": bool(float(st["lb"][a:b].mean()) > 0.8),
                      "bright": round(float(st["Y"][a:b].mean()), 1),
                      "y_first": round(float(st["Y"][a]), 1), "y_last": round(float(st["Y"][b - 1]), 1),
                      "blur_in": bool(st["sharp"][a] < 0.35 * max(1.0, float(np.median(st["sharp"][a:b]))))})
    med = float(np.median([s["measured"]["motion"] for s in shots])) if shots else 0.0
    look, letterbox = _look(st)

    # ---- the sound: beat, drops, how the cuts sit on the beat, speech
    tdir = WORK_DIR / "references" / f"tpl_{slugify(path.stem, 30)}_{int(time.time())}"
    tdir.mkdir(parents=True, exist_ok=True)
    audio = None
    music: dict = {"bpm": None}
    speech = {"has_speech": False, "words_per_min": 0, "language": None}
    if info.has_audio:
        audio = tdir / "audio.flac"
        run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", path, "-t", f"{min(dur, MAX_SECS):.3f}",
             "-vn", "-af", "aresample=async=1:first_pts=0", "-ar", "48000", "-ac", "2", "-c:a", "flac", audio],
            what="reference audio")
        try:
            from .hype import analyze_song
            song = analyze_song(audio)
        except Exception as e:
            warn(AGENT, f"Could not read the beat ({type(e).__name__})")
            song = None
        if song:
            P = song.period
            beats = song.offset + P * np.arange(int(dur / P) + 2)
            cut_t = np.array([s["start"] for s in shots[1:]])
            on = float(np.mean(np.min(np.abs(cut_t[:, None] - beats[None, :]), axis=1) < 0.07)) if len(cut_t) else 0.0
            half = float(np.mean(np.min(np.abs(cut_t[:, None] - (beats - P / 2)[None, :]), axis=1) < 0.07)) if len(cut_t) else 0.0
            music = {"bpm": round(60 / P, 1), "period": P, "offset": song.offset, "drops": [round(d, 3) for d in song.drops],
                     "hits": [[round(t, 3), round(s, 3)] for t, s in song.hits if t < dur],
                     "cuts_on_beat": round(on, 3), "cuts_on_half_beat": round(half, 3)}
            for s in shots:
                mid = s["start"] + s["dur"] / 2
                s["beats"] = round(s["dur"] / P, 2)
                s["low"] = bool(song.is_low(mid))
        if dur <= MAX_SECS:
            try:
                from .transcribe import transcribe
                tr = transcribe(path, tdir, settings.whisper_model, None, True, duration=dur)
                words = [w for sg in tr.get("segments", []) for w in sg["words"]]
                secs = sum(w["end"] - w["start"] for w in words)
                speech = {"has_speech": secs > max(3.0, 0.25 * dur), "words_per_min": round(len(words) / max(dur, 1) * 60),
                          "language": tr.get("language")}
            except Exception as e:
                warn(AGENT, f"Could not listen for speech ({type(e).__name__})")

    # ---- sections (for the effects) from the music
    drops = music.get("drops") or []
    first_drop_shot = None
    for i, s in enumerate(shots):
        t0, t1 = s["start"], s["start"] + s["dur"]
        if any(t0 - 0.06 <= d < t1 for d in drops) and first_drop_shot is None:
            first_drop_shot = i
            s["section"] = "drop"
        elif s.get("low"):
            s["section"] = "calm"
        else:
            s["section"] = "high"
    if first_drop_shot is not None:
        k = first_drop_shot - 1
        P = music.get("period") or 0.5
        while k >= 0 and shots[first_drop_shot]["start"] - shots[k]["start"] <= 4 * P + 0.05 and shots[k]["dur"] <= 1.05 * P:
            shots[k]["section"] = "build"
            k -= 1

    # ---- effects per shot (measured), refined by Claude
    ai = _claude_read(info, shots, settings)
    ai_shots = {}
    if ai:
        for a in ai.get("shots") or []:
            try:
                ai_shots[int(a.get("index"))] = a
            except (TypeError, ValueError):
                pass
    for i, s in enumerate(shots):
        m = s["measured"]
        a = ai_shots.get(i, {})
        fx_ = set(a.get("effects") or [])
        speed = _speed(m, s["dur"], med)
        if "slowmo" in fx_:
            speed = "slowmo"
        elif "speed_ramp" in fx_ and speed in ("normal", "fast"):
            speed = "velocity" if s["dur"] >= 1.0 else "ramp_down"
        elif "fast" in fx_ and speed == "normal":
            speed = "fast"
        framing = _framing(m, a.get("shot_size"))
        if "zoom_in" in fx_ and framing not in ("push",):
            framing = "push"
        elif "zoom_out" in fx_ and framing not in ("pull",):
            framing = "pull"
        t_in = "cut"
        prev = shots[i - 1] if i > 0 else None
        if s["flash_in"] or "flash" in fx_:
            t_in = "flash"
        elif m["zoom_in0"] > 0.12 or (s["blur_in"] and abs(m["zoom"]) > abs(m["pan"])):
            t_in = "zoom"
        elif m["dx0"] > 0.06 or (prev and prev["measured"]["dx1"] > 0.06) or ("blur_transition" in fx_ and i > 0):
            t_in = "whip"
        elif "glitch" in fx_:
            t_in = "glitch"
        elif prev and prev["y_last"] < 12 and prev["bright"] > 30 and s["y_first"] < s["bright"] * 0.6:
            t_in = "dip"                      # the previous shot faded to black and this one fades in
        shake = min(1.0, m["shake"] / 0.012) if m["shake"] > 0.005 else (0.5 if "shake" in fx_ else 0.0)
        s.update({"speed": speed, "framing": framing, "t_in": t_in, "shake": round(shake, 2),
                  "rgb": "rgb_split" in fx_ or t_in == "glitch", "content": a.get("content", ""),
                  "effects": sorted(fx_)})
    if ai and ai.get("look"):
        look = ai["look"]
    letterbox = letterbox or bool(ai and any("letterbox" in (a.get("effects") or []) for a in ai_shots.values()))

    cuts_pm = (len(shots) - 1) / max(dur / 60, 1e-6)
    pacing = "fast" if cuts_pm >= 40 or (speech["has_speech"] and speech["words_per_min"] > 175) else (
        "chill" if cuts_pm < 10 and not speech["has_speech"] else "normal")
    caps = (ai or {}).get("captions") or {}
    title = name or (path.stem.replace("_", " ")[:50])
    tpl = {
        "version": 1, "name": title, "source": src, "created": time.strftime("%Y-%m-%d %H:%M"),
        "duration": round(dur, 3), "fps": fps, "width": info.width, "height": info.height,
        "shots": [{k: v for k, v in s.items() if k != "measured"} | {"motion": round(s["measured"]["motion"], 5),
                                                                       "zoom": round(s["measured"]["zoom"], 3),
                                                                       "pan": round(s["measured"]["pan"], 3)}
                  for s in shots],
        "music": music, "speech": speech, "look": look, "letterbox": letterbox, "pacing": pacing,
        "cuts_per_minute": round(cuts_pm, 1),
        "captions": {"present": bool(caps.get("present")), "style": caps.get("style") or "bold",
                     "position": caps.get("position") or "low", "color": caps.get("color") or ""},
        "hook_text": ((ai or {}).get("hook_text") or "").strip(),
        "summary": ((ai or {}).get("summary") or "").strip() or _summary_da(shots, music, look, letterbox, speech, dur),
        "vibe": (ai or {}).get("vibe", ""),
        "analysed_by": "Claude + målinger" if ai else "målinger",
    }
    if save:
        folder = TEMPLATES_DIR / f"{slugify(title, 40)}_{time.strftime('%Y%m%d-%H%M%S')}"
        folder.mkdir(parents=True, exist_ok=True)
        if audio and audio.exists():
            shutil.copy(audio, folder / "audio.flac")
            tpl["audio"] = "audio.flac"
        try:
            run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{min(1.0, dur / 2):.2f}", "-i", path,
                 "-frames:v", "1", "-vf", "scale=270:480:force_original_aspect_ratio=increase,crop=270:480", "-q:v", "4",
                 folder / "thumb.jpg"], what="template thumbnail")
        except PipelineError:
            pass
        (folder / "template.json").write_text(json.dumps(tpl, indent=1, ensure_ascii=False), encoding="utf-8")
        tpl["path"] = str(folder / "template.json")
        print(f"TEMPLATE={folder / 'template.json'}", flush=True)
    log(AGENT, f"Edit studied in {sw.lap()}: {len(shots)} shots in {dur:.1f}s ({cuts_pm:.0f} cuts/min)"
               + (f", {music['bpm']:.0f} BPM, {music['cuts_on_beat']:.0%} of the cuts on the beat" if music.get("bpm") else "")
               + f", look '{look}'" + (", letterbox" if letterbox else "")
               + (", someone talks" if speech["has_speech"] else ""))
    return tpl


_SPEED_DA = {"slowmo": "slowmotion", "ramp_down": "speed-ramp ned i slowmotion", "ramp_up": "speed-ramp op",
             "velocity": "velocity-ramp", "fast": "hurtig bevægelse"}


def _summary_da(shots: list[dict], music: dict, look: str, letterbox: bool, speech: dict, dur: float) -> str:
    n = len(shots)
    parts = [f"{n} klip på {dur:.0f} sekunder (et nyt klip hvert {dur / max(1, n):.1f}. sekund)."]
    if music.get("bpm"):
        parts.append(f"Musik i {music['bpm']:.0f} BPM, {music['cuts_on_beat']:.0%} af klippene rammer beatet"
                     + (f", drop efter {music['drops'][0]:.1f} sek." if music.get("drops") else "."))
    fx_counts: dict[str, int] = {}
    for s in shots:
        for key in (_SPEED_DA.get(s.get("speed", "")), "flash" if s.get("t_in") == "flash" else None,
                    "zoom-overgange" if s.get("t_in") == "zoom" else None,
                    "whip-pan" if s.get("t_in") == "whip" else None,
                    "rystelser" if s.get("shake", 0) > 0.3 else None,
                    "zoom ind" if s.get("framing") == "push" else None,
                    "zoom ud" if s.get("framing") == "pull" else None):
            if key:
                fx_counts[key] = fx_counts.get(key, 0) + 1
    if fx_counts:
        parts.append("Effekter: " + ", ".join(f"{k} ({v})" for k, v in sorted(fx_counts.items(), key=lambda x: -x[1])[:6]) + ".")
    look_da = {"bw": "sort-hvid", "moody": "mørkt og dystert", "vivid": "stærke farver", "warm": "varme farver",
               "cold": "kolde farver", "cinematic": "filmisk kontrast", "natural": "naturlige farver", "vintage": "vintage"}
    parts.append(f"Look: {look_da.get(look, look)}" + (" med sorte filmbjælker." if letterbox else "."))
    if speech.get("has_speech"):
        parts.append(f"Der bliver talt ({speech['words_per_min']} ord/min).")
    return " ".join(parts)


# --------------------------------------------------------------------------- library

def list_templates() -> list[dict]:
    if not TEMPLATES_DIR.exists():
        return []
    out = []
    for f in TEMPLATES_DIR.glob("*/template.json"):
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"path": str(f), "name": t.get("name", f.parent.name), "summary": t.get("summary", ""),
                    "duration": t.get("duration"), "shots": len(t.get("shots", [])), "bpm": (t.get("music") or {}).get("bpm"),
                    "look": t.get("look"), "has_audio": bool(t.get("audio")), "speech": (t.get("speech") or {}).get("has_speech"),
                    "thumb": str(f.parent / "thumb.jpg") if (f.parent / "thumb.jpg").exists() else "",
                    "time": f.stat().st_mtime, "analysed_by": t.get("analysed_by", "")})
    out.sort(key=lambda x: -x["time"])
    return out


def load(path: str | Path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "template.json"
    if not p.exists():
        raise PipelineError(f"Template not found: {p}")
    t = json.loads(p.read_text(encoding="utf-8"))
    t["path"] = str(p)
    if t.get("audio"):
        t["audio_path"] = str(p.parent / t["audio"])
    return t


def delete(path: str | Path) -> None:
    p = Path(path)
    folder = p.parent if p.name == "template.json" else p
    if folder.resolve().is_relative_to(TEMPLATES_DIR.resolve()) and folder.exists():
        shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------- applying a template

def apply_to_settings(tpl: dict, settings: Settings, explicit: set[str]) -> None:
    """Copy the style choices (length, pacing, captions, look) unless the user chose them."""
    if "max_duration" not in explicit:
        settings.target_duration = float(min(max(tpl.get("duration", 30), 6.0), 180.0))
        settings.max_duration = settings.target_duration
    if "pacing" not in explicit and tpl.get("pacing"):
        settings.pacing = tpl["pacing"]
    caps = tpl.get("captions") or {}
    if caps.get("present"):
        if "caption_style" not in explicit and caps.get("style"):
            settings.caption_style = caps["style"]
        if "caption_pos" not in explicit and caps.get("position"):
            settings.caption_pos = caps["position"]
        col = caps.get("color") or ""
        if "accent" not in explicit and len(col) == 7 and col.startswith("#"):
            settings.accent = col.upper()
    if "look" not in explicit and tpl.get("look"):
        settings.look = tpl["look"]
    if "zoom_cuts" not in explicit:
        settings.zoom_cuts = tpl.get("cuts_per_minute", 0) >= 10
    settings.style_notes = [f"Copying the edit '{tpl.get('name')}': {tpl.get('summary', '')}"]


def build_shots(tpl: dict, settings: Settings, use_audio: bool, song=None, target: float | None = None):
    """Template -> (shots, sound effects, reel map). With the template's own audio every cut keeps its exact time;
    with other music the cut lengths are kept in beats and laid on the new song's beat grid."""
    from .fx import Shot
    src = tpl.get("shots") or []
    if not src:
        raise PipelineError("The template has no shots.")
    music = tpl.get("music") or {}
    limit = settings.effective_max() if target is None else target
    P_ref = music.get("period")
    rm = {"start": 0.0, "loop": 0.0, "beat": P_ref or 0.5, "unit": P_ref or 0.5, "note": ""}
    lengths: list[float] = []
    if use_audio or not (song and P_ref):
        lengths = [s["dur"] for s in src]
        rm["note"] = f"exact timing of '{tpl.get('name')}'"
    else:
        # same rhythm in beats, on the new song (start chosen like the hype planner: build-up, then the drop)
        from .hype import choose_start
        start = choose_start(song, min(limit, tpl.get("duration", 30)))
        rm.update(start=start, beat=song.period, unit=song.period,
                  note=f"rhythm of '{tpl.get('name')}' on your music ({60 / song.period:.0f} BPM)")
        for s in src:
            b = max(0.5, round(s["dur"] / P_ref * 2) / 2)
            lengths.append(b * song.period)
    # fit the platform limit
    total, keep = 0.0, []
    for i, L in enumerate(lengths):
        if total + L > limit + 1e-6 and keep:
            break
        keep.append(i)
        total += L
    cuts = np.round(np.concatenate([[0.0], np.cumsum([lengths[i] for i in keep])]) * FPS).astype(int)
    shots, sfx = [], []
    ref_hits = [(float(t), float(s)) for t, s in (music.get("hits") or [])] if use_audio else []
    for j, i in enumerate(keep):
        s = src[i]
        frames = max(1, int(cuts[j + 1] - cuts[j]))
        speed = s.get("speed", "normal")
        base = 1.0
        if speed == "fast":
            speed, base = "normal", 1.35
        sh = Shot(src_start=0.0, frames=frames, out_start=cuts[j] / FPS, speed=speed, base_speed=base,
                  framing=s.get("framing", "wide"), section=s.get("section", "high"), t_in=s.get("t_in", "cut"))
        sh.grade = "moody" if sh.section in ("calm", "build") else "hype"
        lb = 1.0 if (tpl.get("letterbox") or s.get("letterbox")) else 0.0
        sh.letterbox = (lb, lb)
        sh.direction = 1 if (s.get("pan", 0) >= 0) else -1
        if s.get("shake", 0) > 0.25:
            sh.events.append([0.0, "shake", round(0.4 + 0.6 * s["shake"], 2)])
        if s.get("rgb"):
            sh.events.append([0.0, "rgb", 0.6])
        for ft in s.get("flashes") or []:
            if ft < sh.duration:
                sh.events.append([round(ft, 3), "flash", 0.8])
        if sh.t_in == "flash":
            sh.events.append([0.0, "pulse", 0.12])
        if sh.section == "drop":
            sh.events += [[0.0, "shake", 1.0], [0.0, "rgb", 0.9]]
        if use_audio:          # zoom pulses on the bass hits of the original song
            for t, st in ref_hits:
                lt = t - sh.out_start
                if 0.08 <= lt < sh.duration - 0.02:
                    sh.events.append([round(lt, 4), "pulse", round(0.03 + 0.05 * st, 4)])
        sh.audio_gain = 0.6
        sh.note = (s.get("content") or "")[:80]
        shots.append(sh)
    # transitions need frames on both sides (same rule as the hype planner)
    for i, sh in enumerate(shots):
        if sh.t_in in ("zoom", "whip"):
            if i == 0 or sh.frames < 8 or shots[i - 1].frames < 8:
                sh.t_in = "cut"
            else:
                shots[i - 1].t_out = sh.t_in
                sh.direction = shots[i - 1].direction
                if not use_audio:
                    sfx.append((sh.out_start, "whoosh", 0.3))
        elif sh.t_in == "dip" and i > 0:
            shots[i - 1].t_out = "dip"
    if not use_audio:          # other music: add the impact/riser design like the hype edit
        for i, sh in enumerate(shots):
            if sh.section == "drop":
                sfx.append((sh.out_start, "impact", 0.7))
                k = i
                while k > 0 and shots[k - 1].section == "build":
                    k -= 1
                if sh.out_start - shots[k].out_start >= 0.9:
                    sfx.append((shots[k].out_start, f"riser:{sh.out_start - shots[k].out_start:.3f}", 0.32))
    rm["drops"] = [i for i, sh in enumerate(shots) if sh.section == "drop"]
    return shots, sfx, rm

