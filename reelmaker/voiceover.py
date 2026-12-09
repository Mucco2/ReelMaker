"""Voiceover edit - your footage cut to a narrated script (text to speech).

The voice decides the rhythm: a new shot at every sentence, long sentences split on word boundaries, cuts nudged
onto the music's beat. Footage is picked by the excitement analysis - or, with a Claude key, Claude reads the script
and matches every shot to what the narrator is saying at that moment (B-roll matching).
Gentle camera moves (push-ins, pans, pull-backs) keep every shot alive, and the captions follow the voice word by word.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .config import FPS, Settings
from .director import EditPlan, _FALLBACK_MODELS, _have_credentials, _rules_text, ai_plan, clean_word
from .utils import MediaInfo, log, probe, warn

AGENT = "Director"
FRAMINGS = ["push", "wide", "pull", "pan", "medium", "push", "pan", "pull"]


def _cut_points(vt: dict, D: float, pacing: str, beat: float | None) -> list[float]:
    words = [w for s in vt.get("segments", []) for w in s["words"]]
    starts = [s["start"] for s in vt.get("segments", [])]
    max_len = {"fast": 1.7, "normal": 2.5, "chill": 3.6}.get(pacing, 2.5)
    cuts = [0.0]
    for t in [t for t in starts[1:] if 0.6 < t < D - 0.6] + [D]:
        while t - cuts[-1] > max_len * 1.3:
            target = cuts[-1] + max_len
            cand = [w["start"] for w in words if cuts[-1] + 0.9 < w["start"] < t - 0.9]
            c = min(cand, key=lambda x: abs(x - target)) if cand else target
            cuts.append(c if abs(c - target) <= 0.7 else target)
        if t - cuts[-1] >= 0.7 or len(cuts) == 1:
            cuts.append(t)
        else:
            cuts[-1] = t
    if beat:                                  # nudge cuts onto the beat when it's close
        for i in range(1, len(cuts) - 1):
            b = round(cuts[i] / beat) * beat
            if abs(b - cuts[i]) < 0.22 and cuts[i - 1] + 0.5 < b < cuts[i + 1] - 0.5:
                cuts[i] = b
    return cuts


_SCHEMA = {
    "type": "object",
    "properties": {"shots": {"type": "array", "items": {
        "type": "object",
        "properties": {"video": {"type": "integer"}, "time": {"type": "number"}},
        "required": ["video", "time"], "additionalProperties": False}}},
    "required": ["shots"], "additionalProperties": False,
}

_SYSTEM = """You are a short-form video editor cutting B-roll under a voiceover. You get still frames from the creator's
footage (labelled with video number and second) and the shot list: for every shot, what the narrator says during it.
Pick footage for EVERY shot, in order: video = the video number, time = the second of the best matching moment.
- Match the picture to the words when you can (a phone when they talk about phones, a car when they say drive ...).
- The first shot must be the most eye-catching. Avoid using the same moment twice; vary wide shots and details.
- Skip black, blurry, logo or title frames."""


def _claude_match(sources: list, frames: list, texts: list[str], durations: list[float],
                  settings: Settings) -> list[dict] | None:
    from .montage import _frames_b64
    if settings.ai == "off" or (settings.ai == "auto" and not _have_credentials()):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    content: list[dict] = []
    for si, s in enumerate(sources):
        ts = [t for v, t, _ in frames if v == si]
        content.append({"type": "text", "text": f"=== Video {si + 1} ({s.info.duration:.1f}s) ==="})
        for t, img in zip(ts, _frames_b64(s.info.path, ts)):
            if img:
                content += [{"type": "text", "text": f"[video {si + 1} @ {t:.1f}s]"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}}]
    if not any(c["type"] == "image" for c in content):
        return None
    lines = "\n".join(f"{i + 1}. ({d:.1f}s) \"{t}\"" for i, (t, d) in enumerate(zip(texts, durations)))
    content.append({"type": "text", "text": f"Shot list ({len(texts)} shots):\n{lines}"
                    + (f"\n\nThe creator's instructions:\n{settings.prompt.strip()}" if (settings.prompt or "").strip() else "")})
    kwargs = dict(model=settings.ai_model, max_tokens=16000, system=_SYSTEM,
                  messages=[{"role": "user", "content": content}],
                  output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _SCHEMA}})
    if settings.ai_model in _FALLBACK_MODELS:
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"
    log(AGENT, f"Claude is matching the footage to the voiceover ({len(texts)} shots)...")
    try:
        with anthropic.Anthropic().beta.messages.stream(**kwargs) as stream:
            resp = stream.get_final_message()
        if resp.stop_reason in ("refusal", "max_tokens"):
            return None
        data = json.loads("".join(b.text for b in resp.content if b.type == "text"))
    except Exception as e:
        warn(AGENT, f"Claude unavailable ({type(e).__name__}) - picking the footage with the built-in rules")
        return None
    shots = data.get("shots") if isinstance(data, dict) else None
    return shots if isinstance(shots, list) and shots else None


def plan_voiceover(infos: list[MediaInfo], works: list[Path], settings: Settings, vt: dict,
                   voice_wav: Path) -> list[EditPlan]:
    from .fx import Shot, _src_fps
    from .hype import Source, _storyboard
    from .montage import _pick, _windows, analyze, beat_grid, excitement, music_start

    D = float(vt.get("duration") or 0) + 0.45
    if D < 1.5:
        raise ValueError("voiceover too short")
    music = Path(settings.music) if settings.music else None
    m_start, loop, beat = 0.0, 0.0, None
    if music:
        m_start = music_start(music, D + 2)
        grid = beat_grid(music, m_start, min(D + 8, 120))
        if grid:
            beat, off = grid
            m_start += off
            mlen = probe(music).duration
            if m_start + D > mlen - 0.05:
                n_beats = int((mlen - m_start) / beat)
                n_beats -= n_beats % 4 if n_beats >= 8 else 0
                loop = n_beats * beat if n_beats >= 4 else 0.0
    cuts = _cut_points(vt, D, settings.pacing, beat)
    fr = np.round(np.array(cuts) * FPS).astype(int)
    n = len(cuts) - 1
    words = [w for s in vt.get("segments", []) for w in s["words"]]
    sent_starts = {round(s["start"], 2) for s in vt.get("segments", [])}

    # the footage
    multi = len(infos) > 1
    sources: list[Source] = []
    for info, w in zip(infos, works):
        an = analyze(info, w)
        dur = max(0.1, info.duration)
        intro = min(4.0, dur * 0.03) if dur > (45.0 if multi else 12.0) else 0.0
        outro = min(6.0, dur * 0.05) if dur > (45.0 if multi else 12.0) else 0.0
        sources.append(Source(info, an, excitement(an), intro, min(dur, max(intro + 1.0, dur - outro)), _src_fps(info)))
    usable = sum(s.usable for s in sources)
    L = float(np.clip(np.median(np.diff(cuts)) if n else 2.0, 0.8, 3.5))
    pool: list[tuple[int, float, float]] = []
    for si, s in enumerate(sources):
        Ls = min(L, s.usable)
        k = max(2, int(round((n + 6) * s.usable / usable)))
        for t0, sc in _pick(_windows(s.an, s.score, Ls, s.lo, s.hi), Ls, k, [], s.usable / (k * 2.5)):
            pool.append((si, t0 + Ls / 2, sc))
    if not pool:
        pool = [(si, (s.lo + s.hi) / 2, 0.0) for si, s in enumerate(sources)]
    ranked = sorted(range(len(pool)), key=lambda i: -pool[i][2])
    order = [ranked[0]] + sorted(ranked[1:], key=lambda i: (pool[i][0], pool[i][1]))

    texts = []
    for i in range(n):
        a, b = cuts[i], cuts[i + 1]
        texts.append(" ".join(w["word"] for w in words if a - 0.05 <= w["start"] < b - 0.05) or "(music)")
    ai_shots = _claude_match(sources, _storyboard(sources, pool, budget=60), texts, list(np.diff(cuts)), settings)

    shots: list[Shot] = []
    used: list[tuple[int, float, float]] = []
    for i in range(n):
        frames = max(1, int(fr[i + 1] - fr[i]))
        sh = Shot(src_start=0.0, frames=frames, out_start=fr[i] / FPS, speed="normal",
                  framing=FRAMINGS[i % len(FRAMINGS)] if frames >= FPS else "wide", section="high")
        sh.grade = "hype"
        sh.audio_gain = 0.3
        sh.direction = 1 if i % 2 == 0 else -1
        S = frames / FPS
        placed = False
        c = ai_shots[i] if ai_shots and i < len(ai_shots) and isinstance(ai_shots[i], dict) else None
        if c is not None:
            try:
                si, T = int(c.get("video", 1)) - 1, float(c.get("time"))
                if 0 <= si < len(sources) and math.isfinite(T):
                    s = sources[si]
                    a = min(max(0.0, T - S / 2), max(0.0, s.info.duration - S - 0.05))
                    sh.source, sh.src_start = si, round(math.floor(a * FPS + 1e-6) / FPS, 4)
                    placed = True
            except (TypeError, ValueError, OverflowError):
                pass
        if not placed:
            for tries in range(len(order) * 2):
                si, centre, _ = pool[order[(i + tries) % len(order)]]
                s = sources[si]
                shift = S * (tries // len(order))                 # second pass: neighbouring footage
                a = min(max(s.lo, centre - S / 2 + shift), max(s.lo, s.hi - S))
                if not any(v == si and a < tb - 0.05 and a + S > ta + 0.05 for v, ta, tb in used) or tries == len(order) * 2 - 1:
                    break
            sh.source, sh.src_start = si, round(math.floor(a * FPS + 1e-6) / FPS, 4)
        used.append((sh.source, sh.src_start, sh.src_start + S))
        # a transition at every new sentence (the effects style), a small punch on the other cuts
        if i > 0 and settings.fx == "insane" and round(cuts[i], 2) in sent_starts and frames >= 10 and shots[-1].frames >= 10:
            sh.t_in = ["zoom", "whip", "cut"][len([x for x in shots if x.t_in != "cut"]) % 3]
        if sh.t_in == "cut" and i > 0:
            sh.events.append([0.0, "pulse", 0.06])
        shots.append(sh)
    sfx = []
    for i, sh in enumerate(shots):
        if sh.t_in in ("zoom", "whip"):
            shots[i - 1].t_out = sh.t_in
            sh.direction = shots[i - 1].direction
            if settings.sfx:
                sfx.append((sh.out_start, "whoosh", 0.22))

    # text for the post
    lang = vt.get("language") or settings.text_language or "en"
    title, desc, tags, emphasis = _rules_text(words, lang)
    decided = "rules"
    hook = settings.hook
    segs = vt.get("segments", [])
    ai = ai_plan(segs, D, max(D, 10), settings, 1) if segs else None
    if ai:
        r = ai[0]
        decided = "Claude"
        hook = hook or (r.get("hook") or "").strip() or None
        title = (r.get("title") or title).strip()
        desc = (r.get("description") or desc).strip()
        if r.get("hashtags"):
            tags = [t if t.startswith("#") else "#" + t for t in (str(x).strip().replace(" ", "") for x in r["hashtags"]) if t]
        if r.get("emphasis_words"):
            emphasis = {clean_word(x) for x in r["emphasis_words"]} - {""}
    plan = EditPlan(segments=[(sh.src_start, round(sh.src_start + sh.duration, 4)) for sh in shots], hook=hook,
                    title=title, description=desc, hashtags=tags, emphasis=emphasis,
                    decided_by="Claude" if (ai_shots or ai) else decided, mode="voiceover",
                    music_start=round(m_start, 4), music_loop=round(loop, 4))
    plan.shots = shots
    plan.sources = [s.info for s in sources]
    plan.sfx_events = sfx
    plan.voice = str(voice_wav)
    plan.voice_transcript = vt
    log(AGENT, f"Voiceover edit: {n} shots over {D:.1f}s of narration"
               + (f", cut on the beat ({60 / beat:.0f} BPM)" if beat else "")
               + (", footage matched to the words by Claude" if ai_shots else ""))
    return [plan]
