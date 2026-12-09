"""Command line: python -m reelmaker <video or link> [options]"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from .config import CAPTION_STYLES, PACING, PLATFORM_LIMITS, Settings
from .utils import ENGINE_DIR, WORK_DIR, PipelineError, find_tool

COMMANDS = {"make", "analyze", "doctor", "clone", "transcribe", "beat", "tts", "publish"}


def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="reelmaker",
        description="Turn any video (file or link) into a ready-to-post vertical reel.",
        epilog="Examples:\n"
               "  reelmaker my_video.mp4\n"
               "  reelmaker https://youtu.be/xyz --max-duration 45 --hook \"This changed everything\"\n"
               "  reelmaker talk.mp4 --reference https://www.tiktok.com/@someone/video/123\n"
               "  reelmaker analyze https://www.instagram.com/reel/abc/\n"
               "  reelmaker clone https://www.tiktok.com/@someone/video/123      (copy an edit -> template)\n"
               "  reelmaker my_clip.mp4 --template templates/<name>/template.json\n"
               "  reelmaker broll.mp4 --voiceover \"Did you know...\" --voice en-US-AndrewMultilingualNeural\n"
               "  reelmaker cars.mp4 --music beat:phonk\n"
               "  reelmaker doctor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command")

    m = sub.add_parser("make", help="edit a video into a reel (default)")
    m.add_argument("input", nargs="+",
                   help="video file path or link (YouTube, TikTok, Instagram, ...); give several to mix them")
    m.add_argument("--mode", choices=["auto", "speech", "montage"],
                   help="auto (default) | speech = edit around what is said | montage = best moments cut to the music")
    m.add_argument("--fx", choices=["insane", "classic"],
                   help="montage style: insane (default: speed ramps, slow motion, shake, flashes, sound effects)"
                        " | classic (plain cuts on the beat)")
    m.add_argument("--text-language", help="language for hook/post text when the video has no speech, e.g. da")
    m.add_argument("--max-duration", type=float, help="longest the reel may be, seconds (default 60)")
    m.add_argument("--count", type=int, choices=range(1, 6), metavar="N",
                   help="make N different reels from the best moments (1-5, default 1)")
    m.add_argument("--platform", choices=sorted(PLATFORM_LIMITS), help="enforce a platform's length limit")
    m.add_argument("--pacing", choices=sorted(PACING), help="how hard to cut pauses (default normal)")
    m.add_argument("--keep-fillers", action="store_true", help="keep um/uh")
    m.add_argument("--reframe", choices=["auto", "face", "smart", "crop", "blur", "fit"], help="how to make it 9:16")
    m.add_argument("--no-zoom", dest="zoom_cuts", action="store_false", default=None, help="no zoom punch-ins on cuts")
    m.add_argument("--no-enhance", dest="enhance", action="store_false", default=None, help="no colour/sharpness boost")
    m.add_argument("--no-captions", dest="captions", action="store_false", default=None)
    m.add_argument("--caption-style", choices=sorted(CAPTION_STYLES))
    m.add_argument("--accent", help="highlight colour, e.g. \"#FF3366\"")
    m.add_argument("--hook", help="big title shown in the first seconds")
    m.add_argument("--prompt", help="instructions for Claude, e.g. \"put video 2 right after the jump in video 1\"")
    m.add_argument("--cta", help="call to action at the end (default: 'follow for more' in the video's language)")
    m.add_argument("--no-cta", action="store_true")
    m.add_argument("--no-progress", dest="progress_bar", action="store_false", default=None)
    m.add_argument("--animator", choices=["hyperframes", "ass"], help="animation engine (default hyperframes)")
    m.add_argument("--music", help="background music: a file, a link (its sound is downloaded) or "
                                   "beat:phonk|trap|house|epic|lofi (made on your PC)")
    m.add_argument("--template", type=Path, help="copy an edit: template.json made by `reelmaker clone`")
    m.add_argument("--template-music", choices=["original", "mine"],
                   help="with --template: use the copied edit's own sound (default) or your --music")
    m.add_argument("--voiceover", help="narrate the reel with this script (text to speech); 'auto' = Claude writes it")
    m.add_argument("--voiceover-file", type=Path, help="read the voiceover script from a text file")
    m.add_argument("--voice", help="voice for the voiceover, e.g. da-DK-JeppeNeural (see `reelmaker tts --list`)")
    m.add_argument("--voice-rate", help="voice speed, e.g. +10%% or -5%%")
    m.add_argument("--edits", type=Path, help="transcript edits (JSON from the window: words cut / corrected)")
    m.add_argument("--look", choices=["auto", "natural", "cinematic", "vivid", "warm", "cold", "bw", "vintage", "moody"],
                   help="colour look")
    m.add_argument("--caption-pos", choices=["high", "mid", "low"], help="where the captions sit (default low)")
    m.add_argument("--no-sfx", dest="sfx", action="store_false", default=None,
                   help="no sound effects (whoosh/pop) in talking videos")
    m.add_argument("--music-volume", type=float, help="0.0-1.0, default 0.12")
    m.add_argument("--whisper-model", help="auto | tiny | base | small | medium | large-v3 | large-v3-turbo "
                                           "(default auto = large-v3-turbo, small for videos over 20 min)")
    m.add_argument("--language", help="force speech language, e.g. en, es, de (default auto-detect)")
    m.add_argument("--ai", choices=["auto", "on", "off"], help="use Claude to pick highlights + write hook (default auto)")
    m.add_argument("--reference", help="a reel you like (link or file) - copies its length and pacing")
    m.add_argument("--style-file", type=Path, help="style.json from `reelmaker analyze`")
    m.add_argument("--out", type=Path, help="output folder")

    a = sub.add_parser("analyze", help="study a reference reel and save its style")
    a.add_argument("input", help="link or file")
    a.add_argument("--save", type=Path, default=Path("style.json"))

    c = sub.add_parser("clone", help="study an edit you like and save it as a template")
    c.add_argument("input", help="link or file of the edit")
    c.add_argument("--name", help="name of the template")
    c.add_argument("--ai", choices=["auto", "on", "off"], default="auto")

    t = sub.add_parser("transcribe", help="write down every word with its timing (JSON)")
    t.add_argument("input", help="video file")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--language")
    t.add_argument("--whisper-model", default="auto")

    b = sub.add_parser("beat", help="make a royalty-free beat")
    b.add_argument("style", choices=["phonk", "trap", "house", "epic", "lofi"])
    b.add_argument("--duration", type=float, default=60.0)
    b.add_argument("--bpm", type=float)
    b.add_argument("--out", type=Path)

    v = sub.add_parser("tts", help="text to speech (or --list the voices)")
    v.add_argument("text", nargs="?", default="")
    v.add_argument("--voice")
    v.add_argument("--rate")
    v.add_argument("--list", action="store_true")

    u = sub.add_parser("publish", help="upload a finished reel to your connected accounts")
    u.add_argument("folder", type=Path, help="the reel's output folder (with reel.mp4 and post.txt)")
    u.add_argument("--to", nargs="+", required=True, choices=["youtube", "tiktok", "instagram", "facebook"])
    u.add_argument("--caption", help="caption with hashtags (default: from post.txt)")
    u.add_argument("--privacy", default="public", help="youtube: public|unlisted|private; tiktok: SELF_ONLY etc.")

    sub.add_parser("doctor", help="check that everything is installed")
    return p


def _settings_from(args: argparse.Namespace) -> tuple[Settings, set[str]]:
    s = Settings()
    explicit: set[str] = set()

    def put(attr: str, value):
        if value is not None:
            setattr(s, attr, value)
            explicit.add(attr)

    put("max_duration", args.max_duration)
    if args.max_duration:
        s.target_duration = args.max_duration
    put("mode", args.mode)
    put("fx", args.fx)
    put("text_language", args.text_language)
    put("count", args.count)
    put("platform", args.platform)
    put("pacing", args.pacing)
    if args.keep_fillers:
        put("remove_fillers", False)
    put("reframe", args.reframe)
    put("zoom_cuts", args.zoom_cuts)
    put("enhance", args.enhance)
    put("captions", args.captions)
    put("caption_style", args.caption_style)
    put("accent", args.accent)
    put("hook", args.hook.strip() if args.hook and args.hook.strip() else None)
    put("prompt", args.prompt.strip() if args.prompt and args.prompt.strip() else None)
    put("cta", args.cta)
    if args.no_cta:
        s.cta = None
    put("progress_bar", args.progress_bar)
    put("animator", args.animator)
    if args.music:
        m = args.music.strip().strip('"')
        if not m.lower().startswith(("beat:", "http://", "https://")) and not Path(m).exists():
            raise PipelineError(f"Music file not found: {m}")
        put("music", m)
    if args.template:
        if not args.template.exists():
            raise PipelineError(f"Template not found: {args.template}")
        put("template", args.template.resolve())
    put("template_audio", args.template_music)
    script = args.voiceover
    if args.voiceover_file:
        script = args.voiceover_file.read_text(encoding="utf-8")
    put("voiceover", script.strip() if script and script.strip() else None)
    put("voice", args.voice)
    put("voice_rate", args.voice_rate)
    if args.edits:
        put("edits", args.edits.resolve())
    put("look", args.look)
    put("caption_pos", args.caption_pos)
    put("sfx", args.sfx)
    put("music_volume", args.music_volume)
    put("whisper_model", args.whisper_model)
    put("language", args.language)
    put("ai", args.ai)
    put("out_dir", args.out.resolve() if args.out else None)
    return s, explicit


def doctor() -> int:
    ok = True

    def line(name: str, good: bool, detail: str = "", optional: bool = False):
        nonlocal ok
        mark = "\033[92mOK \033[0m" if good else ("\033[93m-- \033[0m" if optional else "\033[91mNO \033[0m")
        if not good and not optional:
            ok = False
        print(f"  {mark} {name:<22} {detail}")

    print("ReelMaker doctor")
    line("ffmpeg", bool(find_tool("ffmpeg")), find_tool("ffmpeg") or "run setup.bat")
    line("ffprobe", bool(find_tool("ffprobe")), find_tool("ffprobe") or "run setup.bat")
    line("yt-dlp", importlib.util.find_spec("yt_dlp") is not None or bool(find_tool("yt-dlp")))
    line("faster-whisper", importlib.util.find_spec("faster_whisper") is not None, "speech -> captions")
    line("opencv (faces)", importlib.util.find_spec("cv2") is not None, "smart crop", optional=True)
    face_model = Path(__file__).resolve().parent.parent / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    line("face model", face_model.exists(), str(face_model.name), optional=True)
    line("node", bool(shutil.which("node")), shutil.which("node") or "install Node.js 22+")
    line("hyperframes", (ENGINE_DIR / "node_modules" / "hyperframes").exists(), "animations")
    line("gsap", (ENGINE_DIR / "node_modules" / "gsap").exists())
    chrome_dir = Path.home() / ".cache" / "hyperframes" / "chrome"
    line("headless chrome", chrome_dir.exists(), "used by hyperframes")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                   or (Path.home() / ".config" / "anthropic").exists())
    line("Claude AI director", has_key, "set ANTHROPIC_API_KEY to enable (optional)", optional=True)
    line("edge-tts (voices)", importlib.util.find_spec("edge_tts") is not None, "voiceover / text to speech",
         optional=True)
    print("All good!" if ok else "Something is missing - run setup.bat")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    from .utils import load_saved_api_key
    load_saved_api_key()
    argv = list(sys.argv[1:] if argv is None else argv)
    # `reelmaker video.mp4 ...` and `reelmaker --hook X video.mp4` both mean `make`
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "make")
    parser = _make_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "clone":
            from .clone import analyze as clone_edit
            s = Settings()
            s.ai = args.ai
            tpl = clone_edit(args.input, s, name=args.name)
            print(json.dumps({k: tpl[k] for k in ("name", "duration", "summary", "look", "pacing") if k in tpl},
                             indent=2, ensure_ascii=False))
            return 0
        if args.command == "transcribe":
            from .transcribe import transcribe
            from .utils import file_fingerprint, probe, slugify
            v = Path(args.input).resolve()
            info = probe(v)
            w = WORK_DIR / f"{slugify(v.stem)}_{file_fingerprint(v)}"
            w.mkdir(parents=True, exist_ok=True)
            tr = transcribe(v, w, args.whisper_model, args.language, info.has_audio, duration=info.duration)
            tr["duration"] = info.duration
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
            print(f"TRANSCRIPT={args.out.resolve()}", flush=True)
            return 0
        if args.command == "beat":
            from .beats import generate
            out = generate(args.style, args.duration, args.bpm, out=args.out.resolve() if args.out else None)
            print(f"BEAT={out}", flush=True)
            return 0
        if args.command == "tts":
            from .voice import list_voices, synthesize
            if args.list or not args.text:
                for v in list_voices():
                    print(f"{v['id']:<34} {v['label']}")
                return 0
            wav, tr = synthesize(args.text, args.voice, args.rate)
            print(f"VOICE={wav}  ({tr.get('duration', 0):.1f}s)", flush=True)
            return 0
        if args.command == "publish":
            from .publish import publish_folder
            res = publish_folder(args.folder, args.to, caption=args.caption, privacy=args.privacy)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if all(r.get("ok") for r in res.values()) else 3
        if args.command == "analyze":
            from .reference import analyze
            profile = analyze(args.input, WORK_DIR / "references", save_to=args.save.resolve())
            print(json.dumps(profile, indent=2))
            print(f"Saved -> {args.save.resolve()}  (use it with --style-file)")
            return 0
        from .pipeline import make_reel
        settings, explicit = _settings_from(args)
        src = args.input[0] if len(args.input) == 1 else args.input
        make_reel(src, settings, ref=args.reference, style_file=args.style_file, explicit=explicit)
        return 0
    except PipelineError as e:
        print(f"\n\033[91mERROR:\033[0m {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
