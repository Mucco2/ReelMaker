"""Voice agent - text to speech for voiceovers, with exact word timings for the captions.

Main engine: Microsoft's neural voices (the same ones Edge's "Read aloud" uses) through edge-tts - natural Danish,
English, Swedish, Norwegian, German and Spanish voices, and word-by-word timings so captions follow the voice exactly.
Backup (offline): the Windows voices (System.Speech), timed afterwards by Whisper.
Claude can also write the script from the footage (ai_script).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import wave
from pathlib import Path

from .utils import WORK_DIR, PipelineError, ffmpeg, log, probe, run, warn

AGENT = "Voice"

# Curated voices for the UI: (id, label, language)
VOICES = [
    ("da-DK-JeppeNeural", "Jeppe (dansk, mand)", "da"),
    ("da-DK-ChristelNeural", "Christel (dansk, kvinde)", "da"),
    ("en-US-AndrewMultilingualNeural", "Andrew (engelsk, mand, varm)", "en"),
    ("en-US-AvaMultilingualNeural", "Ava (engelsk, kvinde)", "en"),
    ("en-US-BrianMultilingualNeural", "Brian (engelsk, mand, afslappet)", "en"),
    ("en-US-EmmaMultilingualNeural", "Emma (engelsk, kvinde, glad)", "en"),
    ("en-US-ChristopherNeural", "Christopher (engelsk, dyb stemme)", "en"),
    ("en-GB-RyanNeural", "Ryan (britisk, mand)", "en"),
    ("en-GB-SoniaNeural", "Sonia (britisk, kvinde)", "en"),
    ("sv-SE-MattiasNeural", "Mattias (svensk, mand)", "sv"),
    ("sv-SE-SofieNeural", "Sofie (svensk, kvinde)", "sv"),
    ("nb-NO-FinnNeural", "Finn (norsk, mand)", "no"),
    ("nb-NO-PernilleNeural", "Pernille (norsk, kvinde)", "no"),
    ("de-DE-ConradNeural", "Conrad (tysk, mand)", "de"),
    ("de-DE-KatjaNeural", "Katja (tysk, kvinde)", "de"),
    ("es-ES-AlvaroNeural", "Álvaro (spansk, mand)", "es"),
    ("es-ES-ElviraNeural", "Elvira (spansk, kvinde)", "es"),
]
DEFAULT_VOICE = {"da": "da-DK-JeppeNeural", "en": "en-US-AndrewMultilingualNeural", "sv": "sv-SE-MattiasNeural",
                 "no": "nb-NO-FinnNeural", "de": "de-DE-ConradNeural", "es": "es-ES-AlvaroNeural"}
TICKS = 10_000_000          # edge-tts offsets are in 100 ns units


def _fallback_voice(voice: str) -> str | None:
    """A multilingual voice of the same gender that can read the same language (when a voice is down)."""
    label = next((lab for vid, lab, _ in VOICES if vid == voice), "")
    female = "kvinde" in label or any(n in voice for n in ("Christel", "Ava", "Emma", "Sonia", "Sofie", "Pernille",
                                                           "Katja", "Elvira", "Jenny"))
    fb = "en-US-AvaMultilingualNeural" if female else "en-US-AndrewMultilingualNeural"
    return fb if fb != voice else ("en-US-EmmaMultilingualNeural" if female else "en-US-BrianMultilingualNeural")


def voice_language(voice: str) -> str:
    for vid, _, lang in VOICES:
        if vid == voice:
            return lang
    loc = (voice or "en").split("-")[0].lower()
    return {"nb": "no", "nn": "no"}.get(loc, loc)


def _rate(rate: str | int | float | None) -> str:
    """'+10%', 10, '1.1' -> '+10%'."""
    if rate is None or rate == "":
        return "+0%"
    s = str(rate).strip()
    if re.fullmatch(r"[+-]\d+%", s):
        return s
    try:
        v = float(s.rstrip("%"))
    except ValueError:
        return "+0%"
    if 0.3 <= v <= 3.0 and "%" not in s and "." in s:    # a speed factor like 1.15
        v = (v - 1) * 100
    v = max(-50, min(100, round(v)))
    return f"{'+' if v >= 0 else '-'}{abs(v)}%"


def clean_script(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text or "")       # stage directions like [pause] (laughs)
    text = re.sub(r"[*_#>`~]+", " ", text)                        # markdown
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------------------------------------------------------- word timings -> transcript

_TOKEN_CLEAN = re.compile(r"[^\w%$€£'-]+", re.UNICODE)


def _norm(w: str) -> str:
    return _TOKEN_CLEAN.sub("", w.lower())


def _to_transcript(words: list[dict], script: str, language: str) -> dict:
    """Edge's word boundaries have no punctuation: put it back from the script, then split into sentences."""
    tokens = script.split()
    ti = 0
    out = []
    for w in words:
        target = _norm(w["word"])
        found = None
        for k in range(ti, min(len(tokens), ti + 6)):           # tolerate tokens the engine skipped
            tk = _norm(tokens[k])
            if tk and target and (tk == target or tk.startswith(target) or target.startswith(tk)):
                found = k
                break
        if found is not None:
            word = tokens[found]
            ti = found + 1
        else:
            word = w["word"]
        out.append({**w, "word": word})
    segments, cur = [], []
    for w in out:
        cur.append(w)
        if re.search(r"[.!?…]['\"”»)]*$", w["word"]):
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)
    return {"language": language, "segments": [
        {"start": s[0]["start"], "end": s[-1]["end"], "text": " ".join(x["word"] for x in s), "words": s}
        for s in segments if s]}


# --------------------------------------------------------------------------- engines

def _edge(text: str, voice: str, rate: str, mp3: Path) -> list[dict]:
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    words = []
    with mp3.open("wb") as f:
        for chunk in comm.stream_sync():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                s = chunk["offset"] / TICKS
                e = s + chunk["duration"] / TICKS
                words.append({"start": round(s, 3), "end": round(max(e, s + 0.05), 3), "word": chunk["text"],
                              "prob": 1.0})
    if not mp3.exists() or mp3.stat().st_size < 1000:
        raise PipelineError("The voice service returned no audio.")
    return words


def _edge_retry(text: str, voice: str, rate: str, mp3: Path, tries: int = 3) -> list[dict]:
    """The free voice service drops connections now and then: try again with a growing pause."""
    last: Exception | None = None
    for k in range(tries):
        try:
            return _edge(text, voice, rate, mp3)
        except Exception as e:
            last = e
            mp3.unlink(missing_ok=True)
            time.sleep(1.0 + 1.5 * k)
    raise last if last else PipelineError("voice service failed")


def _chunks(text: str, limit: int = 280) -> list[str]:
    """Whole sentences, grouped into pieces of at most ~limit characters."""
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    out, cur = [], ""
    for snt in sentences:
        if cur and len(cur) + len(snt) + 1 > limit:
            out.append(cur)
            cur = snt
        else:
            cur = f"{cur} {snt}".strip()
    if cur:
        out.append(cur)
    return out


def _read_wav(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, f.getnchannels())
    return data


def _edge_long(text: str, voice: str, rate: str, wav: Path) -> list[dict]:
    """Synthesise sentence groups one by one (a failure only repeats one piece) and join them."""
    import numpy as np
    parts, words, t = [], [], 0.0
    gap = np.zeros((int(0.12 * 48000), 2), dtype="<i2")         # a short breath between pieces
    for i, piece in enumerate(_chunks(text)):
        mp3 = wav.with_name(f"{wav.stem}_p{i}.mp3")
        pw = wav.with_name(f"{wav.stem}_p{i}.wav")
        got = _edge_retry(piece, voice, rate, mp3)
        run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", mp3, "-ar", "48000", "-ac", "2",
             "-c:a", "pcm_s16le", pw], what="voice conversion")
        data = _read_wav(pw)
        mp3.unlink(missing_ok=True)
        pw.unlink(missing_ok=True)
        if parts:
            parts.append(gap)
            t += len(gap) / 48000
        words += [{**w, "start": round(w["start"] + t, 3), "end": round(w["end"] + t, 3)} for w in got]
        parts.append(data)
        t += len(data) / 48000
    allp = np.concatenate(parts) if parts else np.zeros((4800, 2), dtype="<i2")
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(allp.astype("<i2").tobytes())
    return words


def align_script(script: str, timed: list[dict]) -> list[dict]:
    """Put the script's own words on the timings Whisper heard (the backup voice can be mis-heard)."""
    import difflib
    tokens = script.split()
    if not tokens:
        return []
    if not timed:
        return []
    a = [_norm(t) for t in tokens]
    b = [_norm(w["word"]) for w in timed]
    times: list[tuple[float, float] | None] = [None] * len(tokens)
    for m in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(m.size):
            w = timed[m.b + k]
            times[m.a + k] = (float(w["start"]), float(w["end"]))
    span0, span1 = float(timed[0]["start"]), float(timed[-1]["end"])
    i = 0
    while i < len(tokens):                       # fill runs without a match, by character length
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(tokens) and times[j] is None:
            j += 1
        t0 = times[i - 1][1] if i > 0 else span0
        t1 = times[j][0] if j < len(tokens) else span1
        if t1 <= t0:
            t1 = t0 + 0.2 * (j - i)
        lens = [max(1, len(tokens[k])) for k in range(i, j)]
        tot = float(sum(lens))
        c = t0
        for k, ln in zip(range(i, j), lens):
            d = (t1 - t0) * ln / tot
            times[k] = (c, c + d)
            c += d
        i = j
    return [{"start": round(s, 3), "end": round(max(e, s + 0.05), 3), "word": tok, "prob": 1.0}
            for tok, (s, e) in zip(tokens, times)]


def _sapi(text: str, language: str, rate: str, wav: Path) -> None:
    """Windows' own offline voices."""
    if os.name != "nt":
        raise PipelineError("No offline voice on this system.")
    pct = int(rate.rstrip("%"))
    sapi_rate = max(-10, min(10, round(pct / 10)))
    culture = {"da": "da-DK", "en": "en-US", "sv": "sv-SE", "no": "nb-NO", "de": "de-DE", "es": "es-ES"}.get(language, "en-US")
    txt = wav.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$v=$s.GetInstalledVoices()|Where-Object {{$_.VoiceInfo.Culture.Name -eq '{culture}'}}|Select-Object -First 1;"
        "if($v){$s.SelectVoice($v.VoiceInfo.Name)};"
        f"$s.Rate={sapi_rate};"
        f"$s.SetOutputToWaveFile('{wav}');"
        f"$s.Speak([IO.File]::ReadAllText('{txt}',[Text.Encoding]::UTF8));$s.Dispose()"
    )
    run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], what="Windows voice", timeout=300)
    txt.unlink(missing_ok=True)


def synthesize(text: str, voice: str | None = None, rate: str | int | float | None = None,
               language: str | None = None, out_dir: Path | None = None) -> tuple[Path, dict]:
    """Script -> (voice.wav at 48 kHz, transcript with word timings in the voice's own time). Cached."""
    text = clean_script(text)
    if not text:
        raise PipelineError("The voiceover script is empty.")
    language = (language or "").lower() or None
    voice = voice or DEFAULT_VOICE.get(language or "en", DEFAULT_VOICE["en"])
    language = language or voice_language(voice)
    rate = _rate(rate)
    key = hashlib.sha1(f"{text}|{voice}|{rate}".encode("utf-8")).hexdigest()[:14]
    out_dir = out_dir or (WORK_DIR / "voice")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"voice_{key}.wav"
    meta = wav.with_suffix(".json")
    if wav.exists() and meta.exists():
        return wav, json.loads(meta.read_text(encoding="utf-8"))

    words: list[dict] = []
    used = None
    log(AGENT, f"Recording the voiceover with {voice} ({len(text.split())} words)...")
    for v in (voice, _fallback_voice(voice)):
        try:
            words = _edge_long(text, v, rate, wav)
            used = v
            break
        except Exception as e:
            fb = _fallback_voice(voice)
            warn(AGENT, f"The voice {v} is not answering ({type(e).__name__})"
                        + (f" - trying {fb}" if v == voice and fb else ""))
    if used:
        voice = used
    else:  # no internet, service changed ... -> Windows voice
        warn(AGENT, "Online voices unavailable - using the Windows voice")
        raw = wav.with_name(wav.stem + "_sapi.wav")
        _sapi(text, language, rate, raw)
        run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", raw, "-ar", "48000", "-ac", "2",
             "-c:a", "pcm_s16le", wav], what="voice conversion")
        raw.unlink(missing_ok=True)
        words = []

    if words:
        transcript = _to_transcript(words, text, language)
    else:                          # time the words with Whisper, keep the script's own spelling
        from .transcribe import all_words, transcribe
        tw = out_dir / f"t_{key}"
        tw.mkdir(exist_ok=True)
        heard = transcribe(wav, tw, "small", language, True, duration=probe(wav).duration)
        timed = align_script(text, all_words(heard))
        transcript = _to_transcript(timed, text, language) if timed else heard
    dur = probe(wav).duration
    transcript["duration"] = round(dur, 3)
    transcript["voice"] = voice
    meta.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
    log(AGENT, f"Voiceover ready: {dur:.1f}s")
    return wav, transcript


def preview(text: str, voice: str, rate: str | None = None) -> Path:
    """Short MP3 for the 'listen' button in the window."""
    text = clean_script(text)[:400] or "Hej! Sådan lyder min stemme i din video."
    out = WORK_DIR / "ui-tts"
    out.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{text}|{voice}|{_rate(rate)}".encode("utf-8")).hexdigest()[:14]
    mp3 = out / f"p_{key}.mp3"
    if mp3.exists():
        return mp3
    try:
        _edge_retry(text, voice, _rate(rate), mp3, tries=3)
    except Exception:
        wav, _ = synthesize(text, voice, rate, out_dir=out)
        run([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", wav, "-b:a", "128k", mp3], what="preview")
    return mp3


# --------------------------------------------------------------------------- Claude writes the script

LANG_NAMES = {"da": "Danish", "en": "English", "sv": "Swedish", "no": "Norwegian", "de": "German", "es": "Spanish"}

_SCRIPT_SYSTEM = """You write voiceover scripts for viral short-form videos (TikTok, Reels, Shorts).
You see still frames from the creator's footage, in time order. Write what a narrator says over it.
Rules:
- Start with a hook in the first sentence that makes people stay (a bold claim, a question, a surprising fact).
- Short, spoken sentences. Natural, energetic, no filler, no emojis, no hashtags, no stage directions.
- Match what is actually visible; don't invent specific facts you can't see unless the creator gave them.
- End with a strong last line (a punchline, a payoff or a question to the viewer).
- Exactly the language and length you are asked for."""


def ai_script(videos: list[Path], language: str = "da", seconds: float = 30.0, prompt: str = "",
              model: str = "claude-opus-5-5") -> str:
    """Claude watches frames of the footage and writes a voiceover script of about `seconds`."""
    import anthropic
    from .montage import _frames_b64
    content: list[dict] = []
    per = max(3, min(12, int(24 / max(1, len(videos)))))
    for vi, v in enumerate(videos):
        info = probe(v)
        if not info.has_video:
            continue
        times = [info.duration * (k + 0.5) / per for k in range(per)]
        content.append({"type": "text", "text": f"=== Video {vi + 1} ({info.duration:.0f}s) ==="})
        for t, img in zip(times, _frames_b64(v, times)):
            if img:
                content.append({"type": "text", "text": f"[{t:.1f}s]"})
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}})
    words = int(seconds * (2.4 if language in ("da", "de", "no", "sv") else 2.6))
    lang = LANG_NAMES.get(language, "English")
    content.append({"type": "text", "text": (
        f"Write the voiceover in {lang}, about {words} words (~{seconds:.0f} seconds spoken). "
        + (f"The creator says: {prompt.strip()}" if prompt and prompt.strip() else "")
        + "\nReturn only the script text.")})
    client = anthropic.Anthropic()
    resp = client.messages.create(model=model, max_tokens=4000, system=_SCRIPT_SYSTEM,
                                  messages=[{"role": "user", "content": content}],
                                  output_config={"effort": "medium"})
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return clean_script(text.strip('"'))


def list_voices() -> list[dict]:
    return [{"id": v, "label": label, "lang": lang} for v, label, lang in VOICES]


if __name__ == "__main__":  # quick manual test: python -m reelmaker.voice "Hej verden" da-DK-JeppeNeural
    import sys
    p, tr = synthesize(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(p, json.dumps(tr, ensure_ascii=False)[:500])
