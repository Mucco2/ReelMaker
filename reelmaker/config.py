"""All the knobs in one place."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

WIDTH, HEIGHT, FPS = 1080, 1920, 30

# Max length each platform accepts for a reel/short (seconds).
PLATFORM_LIMITS = {
    "tiktok": 600,
    "reels": 180,       # Instagram Reels
    "shorts": 180,      # YouTube Shorts
    "facebook": 90,     # Facebook Reels
    "all": 90,          # safe for every platform
}

# How aggressively dead air is cut between words.
#   gap   = pauses longer than this get cut out
#   pre   = breathing room kept before speech
#   post  = breathing room kept after speech
PACING = {
    "chill":  {"gap": 0.80, "pre": 0.15, "post": 0.30},
    "normal": {"gap": 0.45, "pre": 0.10, "post": 0.20},
    "fast":   {"gap": 0.28, "pre": 0.06, "post": 0.14},
}

FILLER_WORDS = {
    # sounds that are fillers in (almost) every language
    "um", "umm", "uh", "uhh", "uhm", "hmm", "hm", "mm", "mhm", "ah", "eh", "ehm",
    # Danish / Norwegian / Swedish / German
    "øh", "øhm", "øhh", "øhhh", "æh", "æhm", "æhh", "öh", "öhm", "äh", "ähm", "ähh",
}
# Fillers that are REAL words in other languages ("er" = "is" in Danish/Norwegian) - only cut them here.
FILLER_WORDS_BY_LANG = {
    "en": {"er", "erm"},
}


def filler_words(language: str | None) -> set[str]:
    return FILLER_WORDS | FILLER_WORDS_BY_LANG.get((language or "").lower(), set())

# End-screen call to action, picked from the detected speech language.
CTA_TEXT = {
    "en": "FOLLOW FOR MORE", "da": "FØLG FOR MERE", "no": "FØLG FOR MER", "nn": "FØLG FOR MEIR",
    "sv": "FÖLJ FÖR MER", "de": "FOLGE FÜR MEHR", "es": "SÍGUEME PARA MÁS", "fr": "ABONNE-TOI POUR PLUS",
    "it": "SEGUIMI PER ALTRO", "nl": "VOLG VOOR MEER", "pt": "SIGA PARA MAIS", "pl": "OBSERWUJ PO WIĘCEJ",
    "fi": "SEURAA LISÄÄ", "tr": "DAHA FAZLASI İÇİN TAKİP ET",
}

CAPTION_STYLES = {
    # font is fetched from Google Fonts by HyperFrames (cached locally after first use)
    "bold":    {"font": "Montserrat", "weight": 900, "size": 92, "upper": True, "kind": "bold",
                "color": "#FFFFFF", "accent": "#FFE135", "stroke": 11, "box": False},
    "box":     {"font": "Montserrat", "weight": 900, "size": 88, "upper": True, "kind": "box",
                "color": "#FFFFFF", "accent": "#22C55E", "stroke": 9, "box": True},
    "clean":   {"font": "Poppins", "weight": 700, "size": 74, "upper": False, "kind": "clean",
                "color": "#FFFFFF", "accent": "#7DD3FC", "stroke": 0, "box": False},
    # glowing coloured words
    "neon":    {"font": "Montserrat", "weight": 900, "size": 90, "upper": True, "kind": "neon",
                "color": "#FFFFFF", "accent": "#FF2E7E", "stroke": 0, "box": False},
    # one huge word at a time, MrBeast style
    "pop":     {"font": "Montserrat", "weight": 900, "size": 132, "upper": True, "kind": "pop",
                "color": "#FFFFFF", "accent": "#FFE135", "stroke": 14, "box": False},
    # small and subtle
    "minimal": {"font": "Poppins", "weight": 700, "size": 60, "upper": False, "kind": "minimal",
                "color": "#FFFFFF", "accent": "#FFFFFF", "stroke": 0, "box": False},
}

# where the captions sit (y of their centre in the 1080x1920 frame)
CAPTION_POS = {"high": 640, "mid": 960, "low": 1150}

# colour looks for the talking-head cutter (FFmpeg filters). The effects renderer has matching LUTs (fx.py).
LOOK_FILTERS = {
    "auto":      "eq=contrast=1.05:saturation=1.12",
    "natural":   "",
    "cinematic": "eq=contrast=1.1:saturation=1.05,colorbalance=rs=-0.06:gs=-0.01:bs=0.07:rh=0.07:gh=0.01:bh=-0.07",
    "vivid":     "eq=contrast=1.08:saturation=1.38",
    "warm":      "colorbalance=rs=0.05:rm=0.06:bm=-0.05:rh=0.03:bh=-0.05,eq=saturation=1.1",
    "cold":      "colorbalance=rs=-0.04:bs=0.06:bm=0.05:rh=-0.03,eq=saturation=0.95",
    "bw":        "hue=s=0,eq=contrast=1.18",
    "vintage":   "curves=preset=vintage,eq=saturation=0.85",
    "moody":     "eq=contrast=1.12:brightness=-0.04:saturation=0.72,colorbalance=bs=0.05:bm=0.03",
}


@dataclass
class Settings:
    # what kind of edit
    mode: str = "auto"                      # auto | speech | montage (montage = no talking, cut to the music)
    fx: str = "insane"                      # montage style: insane (speed ramps, effects, SFX) | classic
    text_language: str | None = None        # language for hook/post text when the video has no speech

    # length & pacing
    max_duration: float | None = None      # None -> platform limit / auto
    target_duration: float = 60.0           # what we aim for when picking highlights
    pacing: str = "normal"
    remove_fillers: bool = True

    # look
    reframe: str = "auto"                   # auto | face | crop | blur | fit
    zoom_cuts: bool = True                  # alternate 100%/110% zoom on jump cuts
    enhance: bool = True                    # light colour + sharpness boost

    # overlays
    captions: bool = True
    caption_style: str = "bold"
    accent: str | None = None
    hook: str | None = None                 # big title at the start (auto if AI is on)
    prompt: str | None = None               # free-text instructions for Claude ("put video 2 after the jump")
    cta: str | None = "auto"                # "auto" = translated by speech language, None = off
    progress_bar: bool = True
    animator: str = "hyperframes"           # hyperframes | ass

    caption_pos: str = "low"                # high | mid | low
    look: str = "auto"                      # colour look, see LOOK_FILTERS
    sfx: bool = True                        # sound effects (whoosh/pop on zooms and the hook in talking videos)

    # copy an edit ("make it like this one", clone.py)
    template: Path | None = None            # template.json made by `reelmaker clone`
    template_audio: str = "auto"            # original = the template's own sound, mine = --music, auto = original
                                            # unless other music was chosen

    # voiceover (text to speech, voice.py)
    voiceover: str | None = None            # the script, or "auto" = Claude writes it from the footage
    voice: str | None = None                # e.g. da-DK-JeppeNeural
    voice_rate: str | None = None           # e.g. +10%

    # hand edits from the transcript editor
    edits: Path | None = None               # {"cut": [[start, end], ...], "fix": {"<start>": "word"}}

    # audio
    music: Path | str | None = None         # a file, a link (downloaded) or beat:<style> (generated)
    music_volume: float = 0.12
    loudness: float = -14.0                 # LUFS, what TikTok/IG/YT normalise to

    # brains
    whisper_model: str = "auto"             # auto = large-v3-turbo (most accurate), small for very long videos
    count: int = 1                          # how many different reels to make from one video
    language: str | None = None
    ai: str = "auto"                        # auto | on | off  (Claude picks highlights + writes hook)
    ai_model: str = "claude-opus-5-5"

    # output
    platform: str = "all"
    out_dir: Path | None = None

    # filled in while running
    style_notes: list[str] = field(default_factory=list)   # from the Reference Analyst
    speech_language: str | None = None                      # detected by the Transcriber
    cut_ranges: list = field(default_factory=list)          # source ranges cut in the transcript editor
    keep_all: bool = False                                  # the creator edited by hand: keep everything else

    def effective_max(self) -> float:
        limit = PLATFORM_LIMITS.get(self.platform, 90)
        return min(self.max_duration or self.target_duration, limit)

    def pacing_params(self) -> dict:
        return PACING.get(self.pacing, PACING["normal"])

    def resolve_cta(self, language: str | None) -> None:
        if self.cta == "auto":
            self.cta = CTA_TEXT.get((language or "en").lower(), CTA_TEXT["en"])

    def caption_params(self) -> dict:
        p = dict(CAPTION_STYLES.get(self.caption_style, CAPTION_STYLES["bold"]))
        if self.accent:
            p["accent"] = self.accent
        p["y"] = CAPTION_POS.get(self.caption_pos, CAPTION_POS["low"])
        return p

    def look_filter(self) -> str:
        return LOOK_FILTERS.get(self.look, LOOK_FILTERS["auto"]) if (self.enhance or self.look != "auto") else ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
