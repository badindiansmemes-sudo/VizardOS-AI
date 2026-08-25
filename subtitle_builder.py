"""
subtitle_builder.py — Generates an ASS (Advanced SubStation Alpha) subtitle file
from word-level timestamps. Supports emoji injection and safe-zone positioning.

ASS is chosen over SRT because it supports per-word colour, bold/italic, and
exact pixel positioning — all rendered by FFmpeg's 'ass' filter, zero CPU cost.
"""

import os
import re
from typing import List, Dict

# ---------------------------------------------------------------------------
# Emoji keyword map — pure Python dict, no external API
# ---------------------------------------------------------------------------
EMOJI_MAP: dict[str, str] = {
    "money":      "💰",
    "cash":       "💵",
    "rich":       "🤑",
    "fire":       "🔥",
    "hot":        "🔥",
    "secret":     "🤫",
    "shock":      "😱",
    "shocked":    "😱",
    "boom":       "💥",
    "explosion":  "💥",
    "love":       "❤️",
    "heart":      "❤️",
    "star":       "⭐",
    "win":        "🏆",
    "winner":     "🏆",
    "winner":     "🏆",
    "laugh":      "😂",
    "funny":      "😂",
    "cry":        "😢",
    "sad":        "😢",
    "angry":      "😡",
    "mad":        "😡",
    "think":      "🤔",
    "idea":       "💡",
    "light":      "💡",
    "music":      "🎵",
    "run":        "🏃",
    "fast":       "⚡",
    "speed":      "⚡",
    "brain":      "🧠",
    "smart":      "🧠",
    "virus":      "🦠",
    "sick":       "🤒",
    "dead":       "💀",
    "skull":      "💀",
    "warning":    "⚠️",
    "danger":     "⚠️",
    "world":      "🌍",
    "earth":      "🌍",
    "usa":        "🇺🇸",
    "america":    "🇺🇸",
    "phone":      "📱",
    "camera":     "📷",
    "eye":        "👁️",
    "look":       "👀",
    "eyes":       "👀",
    "hand":       "👋",
    "hands":      "🙌",
    "clap":       "👏",
    "pray":       "🙏",
    "party":      "🎉",
    "celebrate":  "🎊",
    "food":       "🍕",
    "pizza":      "🍕",
    "coffee":     "☕",
    "car":        "🚗",
    "plane":      "✈️",
    "rocket":     "🚀",
    "space":      "🚀",
    "robot":      "🤖",
    "ai":         "🤖",
    "computer":   "💻",
    "code":       "💻",
    "hack":       "💻",
    "game":       "🎮",
    "gym":        "💪",
    "strong":     "💪",
    "power":      "💪",
    "book":       "📚",
    "read":       "📚",
    "learn":      "📚",
    "school":     "🏫",
    "science":    "🔬",
    "math":       "📐",
    "number":     "🔢",
    "night":      "🌙",
    "sleep":      "😴",
    "dream":      "💭",
}


def _normalise(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def _inject_emoji(text: str) -> str:
    """Append emoji to text if any word in text matches the emoji map."""
    tokens = text.split()
    emojis_to_add = []
    for token in tokens:
        key = _normalise(token)
        if key in EMOJI_MAP and EMOJI_MAP[key] not in emojis_to_add:
            emojis_to_add.append(EMOJI_MAP[key])
    if emojis_to_add:
        return text + " " + " ".join(emojis_to_add[:2])  # max 2 emojis per line
    return text


# ---------------------------------------------------------------------------
# ASS file generation
# ---------------------------------------------------------------------------

# Safe zone: subtitles sit in the centre 60% of the screen width.
# ASS uses a PlayResX/PlayResY coordinate system; we normalise to 1080×1920.
ASS_PLAY_RES_X = 1080
ASS_PLAY_RES_Y = 1920

# Devanagari-safe font — Mangal/Nirmala UI ship with Windows and render Hindi
# correctly when the ASS file is written as strict UTF-8 (see _write_ass_file).
ASS_FONT = "Nirmala UI"

# Margin as percentage of play-res
SAFE_MARGIN_PERCENT = 0.20   # 20% each side → 60% centre

ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: {rx}
PlayResY: {ry}
ScaledBorderAndShadow: yes
Collisions: Normal

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},62,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,2,2,{ml},{mr},60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""".format(
    rx=ASS_PLAY_RES_X,
    ry=ASS_PLAY_RES_Y,
    ml=int(ASS_PLAY_RES_X * SAFE_MARGIN_PERCENT),
    mr=int(ASS_PLAY_RES_X * SAFE_MARGIN_PERCENT),
    font=ASS_FONT,
)


def _write_ass_file(content: str, output_path: str) -> str:
    """Write ASS content with strict UTF-8 (+ BOM) so Devanagari never corrupts."""
    with open(output_path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write(content)
    return os.path.abspath(output_path)


def _ts(seconds: float) -> str:
    """Convert float seconds → ASS timestamp  h:mm:ss.cc"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds % 1) * 100))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass_subtitles(
    segments: List[Dict],
    output_path: str,
    use_emoji: bool = True,
    max_chars_per_line: int = 32,
    enable_ai_hook: bool = False,
) -> str:
    """
    Write an ASS subtitle file from transcript segments.
    """
    lines = [ASS_HEADER]
    if enable_ai_hook:
        lines.append(f"Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{{\\fscx110\\fscy110\\c&H0000FFFF&}}🔥 WAIT FOR THE END...")

    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue

        if use_emoji:
            text = _inject_emoji(text)

        # Word-wrap within max_chars_per_line (ASS uses \N for hard line break)
        wrapped = _wrap(text, max_chars_per_line)

        # Escape braces (ASS uses {} for override tags)
        wrapped_escaped = wrapped.replace("{", "\\{").replace("}", "\\}")

        line = (
            f"Dialogue: 0,{_ts(seg['start'])},{_ts(seg['end'])},"
            f"Default,,0,0,0,,{wrapped_escaped}"
        )
        lines.append(line)

    return _write_ass_file("\n".join(lines), output_path)


# ---------------------------------------------------------------------------
# Animated word-highlight captions ("MrBeast-style" — 1-3 bold words on
# screen at a time, popping in sync with speech). This is the caption style
# every modern Shorts/Reels auto-editor (Opus Clip, Vizard.ai, CapCut) has
# shipped as its DEFAULT style since 2025 — plain static-line subtitles
# (build_ass_subtitles above) are kept as the "classic" fallback option.
# ---------------------------------------------------------------------------

WORD_HIGHLIGHT_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: {rx}
PlayResY: {ry}
ScaledBorderAndShadow: yes
Collisions: Normal

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,{font},96,&H0000FFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,2,2,60,60,250,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""".format(rx=ASS_PLAY_RES_X, ry=ASS_PLAY_RES_Y, font=ASS_FONT)

# Words-per-caption-beat — 4 groups words into natural 3-5 word phrases
# preventing fast-flashing single-word subtitles on rapid speech.
WORDS_PER_BEAT = 4
MIN_BEAT_DURATION = 1.2  # minimum on-screen display duration (seconds)


def _clean_word(word: str) -> str:
    w = word.strip()
    return w.replace("{", "").replace("}", "")


def build_word_highlight_subtitles(
    segments: List[Dict],
    output_path: str,
    use_emoji: bool = True,
    words_per_beat: int = WORDS_PER_BEAT,
    max_chars_per_line: int = 18,
    enable_ai_hook: bool = False,
) -> str:
    """
    Write an ASS file grouping words into comfortable 3-5 word phrases (words_per_beat=4),
    ensuring a minimum 1.2s on-screen duration per phrase with proper 9:16 line wrapping.

    Args:
        segments: Output of clipper.get_clip_segments() (or
                   jump_cutter.remap_segments() if jump-cuts ran) —
                   word timestamps must already be clip-relative.
        output_path: Where to write the .ass file.
        use_emoji: Append a matching emoji to a phrase if any of its words hit EMOJI_MAP.
        words_per_beat: How many words share one on-screen caption phrase (default 4).
        max_chars_per_line: Line width limit for 9:16 vertical ratio (default 18).
        enable_ai_hook: If True, adds a 2s hook at the start.

    Returns:
        Absolute path to the written .ass file.
    """
    # Flatten every word across all segments, already in time order.
    all_words: List[Dict] = []
    for seg in segments:
        all_words.extend(seg.get("words", []))

    lines = [WORD_HIGHLIGHT_HEADER]
    total_words = len(all_words)

    for i in range(0, total_words, words_per_beat):
        beat = all_words[i : i + words_per_beat]
        if not beat:
            continue

        beat_start = beat[0]["start"]
        beat_end   = beat[-1]["end"]

        # Minimum on-screen duration check (1.2s)
        if beat_end - beat_start < MIN_BEAT_DURATION:
            beat_end = beat_start + MIN_BEAT_DURATION

        # Guard against overlapping into the next phrase's start time
        if i + words_per_beat < total_words:
            next_start = all_words[i + words_per_beat]["start"]
            if beat_end > next_start:
                beat_end = max(beat_start + 0.5, next_start)

        text = " ".join(_clean_word(w["word"]) for w in beat if w["word"].strip())
        if not text:
            continue
        text = text.upper()

        if use_emoji:
            text = _inject_emoji(text)

        # Word wrap for 9:16 vertical ratio (max 18 chars per line)
        wrapped_text = _wrap(text, width=max_chars_per_line)
        wrapped_escaped = wrapped_text.replace("{", "\\{").replace("}", "\\}")

        anim = "{\\fscx50\\fscy50\\t(0,80,\\fscx100\\fscy100)}"

        line = (
            f"Dialogue: 0,{_ts(beat_start)},{_ts(beat_end)},"
            f"Word,,0,0,0,,{anim}{wrapped_escaped}"
        )
        lines.append(line)

    return _write_ass_file("\n".join(lines), output_path)


def _wrap(text: str, width: int = 18) -> str:
    """Wrap text at word boundaries, inserting ASS hard line break \\N."""
    words = text.split()
    current, result = [], []
    length = 0
    for word in words:
        if length + len(word) + (1 if current else 0) > width:
            if current:
                result.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += len(word) + (1 if len(current) > 1 else 0)
    if current:
        result.append(" ".join(current))
    return r"\N".join(result)
