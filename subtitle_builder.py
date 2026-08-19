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
Style: Default,{font},62,&H00FFFFFF,&H000000FF,&H00000000,&HAA000000,-1,0,0,0,100,100,0,0,1,4,2,2,{ml},{mr},60,1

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
) -> str:
    """
    Write an ASS subtitle file from transcript segments.

    Args:
        segments: Output of clipper.get_clip_segments() — timestamps are
                  already re-zeroed relative to the clip start.
        output_path: Where to write the .ass file.
        use_emoji: Whether to append emoji to matching words.
        max_chars_per_line: Wrap text at this width.

    Returns:
        Absolute path to the written .ass file.
    """
    lines = [ASS_HEADER]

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
Style: Word,{font},96,&H0000D7FF,&H000000FF,&H00000000,&HC8000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,250,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""".format(rx=ASS_PLAY_RES_X, ry=ASS_PLAY_RES_Y, font=ASS_FONT)

# Words-per-caption-beat — 1 keeps every word huge & isolated (max punch),
# 2 groups pairs so faster speech doesn't flicker distractingly.
WORDS_PER_BEAT = 2

# Pop-in animation: scale from 70% -> 112% -> 100% over the word's own
# duration (clamped so very short words still get a visible pop).
_POP_MS = 90


def _clean_word(word: str) -> str:
    w = word.strip()
    return w.replace("{", "").replace("}", "")


def build_word_highlight_subtitles(
    segments: List[Dict],
    output_path: str,
    use_emoji: bool = True,
    words_per_beat: int = WORDS_PER_BEAT,
) -> str:
    """
    Write an ASS file where each Dialogue event shows `words_per_beat` words
    (default 2), timed exactly to their own start/end from Whisper's
    word-level timestamps, with a scale "pop" animation on entry and a
    bright accent colour — the karaoke-caption look viewers now expect on
    Shorts/Reels.

    Args:
        segments: Output of clipper.get_clip_segments() (or
                   jump_cutter.remap_segments() if jump-cuts ran) —
                   word timestamps must already be clip-relative.
        output_path: Where to write the .ass file.
        use_emoji: Append a matching emoji to a beat if any of its words hit
                   the EMOJI_MAP.
        words_per_beat: How many words share one on-screen caption "beat".

    Returns:
        Absolute path to the written .ass file.
    """
    # Flatten every word across all segments, already in time order.
    all_words: List[Dict] = []
    for seg in segments:
        all_words.extend(seg.get("words", []))

    lines = [WORD_HIGHLIGHT_HEADER]

    for i in range(0, len(all_words), words_per_beat):
        beat = all_words[i : i + words_per_beat]
        if not beat:
            continue

        beat_start = beat[0]["start"]
        beat_end   = beat[-1]["end"]
        if beat_end <= beat_start:
            beat_end = beat_start + 0.25   # guard against zero-length beats

        text = " ".join(_clean_word(w["word"]) for w in beat if w["word"].strip())
        if not text:
            continue
        text = text.upper()

        if use_emoji:
            text = _inject_emoji(text)

        pop_end = min(_POP_MS, int((beat_end - beat_start) * 1000 * 0.6)) or 1
        # \fscx/\fscy start small, \t animates to 112% then settle at 100%
        anim = (
            f"{{\\fscx70\\fscy70"
            f"\\t(0,{pop_end},\\fscx112\\fscy112)"
            f"\\t({pop_end},{pop_end + 60},\\fscx100\\fscy100)}}"
        )

        line = (
            f"Dialogue: 0,{_ts(beat_start)},{_ts(beat_end)},"
            f"Word,,0,0,0,,{anim}{text}"
        )
        lines.append(line)

    return _write_ass_file("\n".join(lines), output_path)


def _wrap(text: str, width: int) -> str:
    """Wrap text at word boundaries, inserting ASS hard line break \\N."""
    words = text.split()
    current, result = [], []
    length = 0
    for word in words:
        if length + len(word) + (1 if current else 0) > width:
            result.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += len(word) + (1 if len(current) > 1 else 0)
    if current:
        result.append(" ".join(current))
    return r"\N".join(result)
