"""
jump_cutter.py — Auto silence + filler-word trimming (the "jump cut" feature
that Opus Clip / Vizard.ai / CapCut auto-editors ship in 2026).

Uses ONLY the word-level timestamps already produced by transcriber.py —
no extra audio analysis pass needed.

Strategy
────────
  1. Walk the clip's words in order.
  2. Mark a word for removal if it is a filler word (Hindi + English).
  3. Mark the silence BETWEEN two consecutive words for removal if the gap
     exceeds `min_gap` seconds (dead air / long pauses).
  4. Merge everything that's NOT marked for removal into "keep" intervals,
     each padded slightly so cuts don't clip the front/back of a word.
  5. Any keep interval shorter than `min_keep` is folded into its neighbour
     so we never produce a 40ms sliver FFmpeg can choke on.

Everything is expressed in CLIP-RELATIVE time (0.0 = clip_start), matching
the convention already used by clipper.get_clip_segments().

Public API
──────────
  compute_keep_segments(transcript, clip_start, clip_end) -> List[(float,float)]
  remap_segments(segments, keep_segments)                 -> List[dict]  (for subtitles)
  remapped_duration(keep_segments)                        -> float
  apply_jump_cuts(source_path, keep_segments, out_path)    -> str (path to out)
"""

import re
import subprocess
from typing import List, Tuple, Dict

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
MIN_SILENCE_GAP = 0.55   # seconds — pauses longer than this get cut
EDGE_PAD        = 0.06   # seconds kept on each side of a cut boundary
MIN_KEEP_LEN    = 0.30   # seconds — shorter keep-segments get merged away
MIN_TOTAL_CUT_TO_BOTHER = 0.5   # skip the whole feature if savings are trivial

# Hindi + English filler words (normalised: lowercase, punctuation stripped)
FILLER_WORDS: set = {
    # Hindi
    "मतलब", "यानी", "यानि", "अं", "उम", "हम्म", "वो", "तो", "बेसिकली",
    "ऐसा", "है ना", "पता", "क्या बोलू", "क्या बताऊं",
    # Hinglish / romanised
    "matlab", "yani", "basically", "actually", "obviously",
    "umm", "um", "uh", "uhh", "hmm", "hmmm", "err", "erm",
    "like", "you", "know",   # only meaningful as "you know" but caught individually is fine here
    "toh", "na", "haan", "achha",
}

_FILLER_PHRASES = {"you know", "i mean", "kind of", "sort of", "है ना", "क्या बोलू"}


def _normalise(word: str) -> str:
    return re.sub(r"[^\wऀ-ॿ]", "", word.lower())


def _clip_words(transcript: dict, clip_start: float, clip_end: float) -> List[dict]:
    words = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words", []):
            if clip_start <= w["start"] < clip_end:
                words.append(w)
    words.sort(key=lambda w: w["start"])
    return words


# ---------------------------------------------------------------------------
# 1. Compute keep segments
# ---------------------------------------------------------------------------

def compute_keep_segments(
    transcript: dict,
    clip_start: float,
    clip_end: float,
    min_gap: float = MIN_SILENCE_GAP,
    remove_fillers: bool = True,
) -> List[Tuple[float, float]]:
    """
    Returns a list of (start, end) tuples, in clip-relative seconds
    (0.0 = clip_start), describing the parts of the clip worth keeping.
    If nothing meaningful can be cut, returns [(0.0, clip_end - clip_start)]
    unchanged — callers should treat that as "no-op, skip jump-cut step".
    """
    duration = clip_end - clip_start
    words = _clip_words(transcript, clip_start, clip_end)

    if len(words) < 4 or duration <= 0:
        return [(0.0, duration)]

    # Build a list of "cut" intervals (clip-relative), then invert them.
    cuts: List[Tuple[float, float]] = []

    prev_end = 0.0
    for w in words:
        w_start = w["start"] - clip_start
        w_end   = w["end"]   - clip_start

        gap = w_start - prev_end
        if gap > min_gap:
            cuts.append((prev_end + EDGE_PAD, w_start - EDGE_PAD))

        if remove_fillers:
            norm = _normalise(w["word"])
            if norm in FILLER_WORDS and (w_end - w_start) < 1.2:
                cuts.append((w_start, w_end))

        prev_end = max(prev_end, w_end)

    # Trailing silence after the last word
    if duration - prev_end > min_gap:
        cuts.append((prev_end + EDGE_PAD, duration))

    if not cuts:
        return [(0.0, duration)]

    # Merge overlapping/adjacent cut intervals
    cuts.sort()
    merged_cuts: List[List[float]] = []
    for c_start, c_end in cuts:
        c_start, c_end = max(0.0, c_start), min(duration, c_end)
        if c_end <= c_start:
            continue
        if merged_cuts and c_start <= merged_cuts[-1][1] + 0.02:
            merged_cuts[-1][1] = max(merged_cuts[-1][1], c_end)
        else:
            merged_cuts.append([c_start, c_end])

    total_cut = sum(e - s for s, e in merged_cuts)
    if total_cut < MIN_TOTAL_CUT_TO_BOTHER:
        return [(0.0, duration)]

    # Invert cuts -> keep segments
    keep: List[Tuple[float, float]] = []
    cursor = 0.0
    for c_start, c_end in merged_cuts:
        if c_start > cursor:
            keep.append((cursor, c_start))
        cursor = max(cursor, c_end)
    if cursor < duration:
        keep.append((cursor, duration))

    # Drop slivers outright — a short keep-segment surrounded by cuts must be
    # REMOVED, not stitched onto its neighbour (stitching would silently
    # re-include the cut audio/video sitting between the two segments).
    cleaned: List[Tuple[float, float]] = [
        (s, e) for s, e in keep if (e - s) >= MIN_KEEP_LEN
    ]

    return cleaned if cleaned else [(0.0, duration)]


def remapped_duration(keep_segments: List[Tuple[float, float]]) -> float:
    return round(sum(e - s for s, e in keep_segments), 3)


# ---------------------------------------------------------------------------
# 2. Remap subtitle segments onto the compressed timeline
# ---------------------------------------------------------------------------

def _remap_point(t: float, keep_segments: List[Tuple[float, float]]) -> float:
    """Map a clip-relative timestamp to its position on the jump-cut timeline."""
    offset = 0.0
    for s, e in keep_segments:
        if t < s:
            return offset  # fell in a cut gap before this segment — snap forward
        if s <= t <= e:
            return offset + (t - s)
        offset += (e - s)
    return offset  # past the end — clamp to total duration


def remap_segments(segments: List[Dict], keep_segments: List[Tuple[float, float]]) -> List[Dict]:
    """
    Re-times subtitle segments (as returned by clipper.get_clip_segments)
    onto the post-jump-cut timeline. Words that fall entirely inside a cut
    gap are dropped; segments with no surviving words are dropped too.
    """
    if len(keep_segments) == 1 and keep_segments[0][0] == 0.0:
        return segments  # no-op case

    def _in_any_keep(t: float) -> bool:
        return any(s - 0.03 <= t <= e + 0.03 for s, e in keep_segments)

    remapped: List[Dict] = []
    for seg in segments:
        new_words = []
        for w in seg.get("words", []):
            if not _in_any_keep(w["start"]):
                continue
            new_words.append({
                **w,
                "start": round(_remap_point(w["start"], keep_segments), 3),
                "end":   round(_remap_point(w["end"],   keep_segments), 3),
            })
        if not new_words:
            continue
        remapped.append({
            "start": new_words[0]["start"],
            "end":   new_words[-1]["end"],
            "text":  seg["text"],
            "words": new_words,
        })
    return remapped


# ---------------------------------------------------------------------------
# 3. Apply the cuts to the actual video file via FFmpeg trim+concat
# ---------------------------------------------------------------------------

def apply_jump_cuts(source_path: str, keep_segments: List[Tuple[float, float]], out_path: str) -> str:
    """
    Re-encodes `source_path`, keeping only `keep_segments` (clip-relative
    seconds), concatenated back-to-back with no gaps. No-op passthrough if
    there's only one keep segment spanning the whole clip.
    """
    if len(keep_segments) <= 1:
        # Nothing to cut — just copy through untouched.
        import shutil
        shutil.copy2(source_path, out_path)
        return out_path

    filter_parts = []
    v_labels, a_labels = [], []
    for i, (s, e) in enumerate(keep_segments):
        filter_parts.append(
            f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]"
        )
        filter_parts.append(
            f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]"
        )
        v_labels.append(f"[v{i}]")
        a_labels.append(f"[a{i}]")

    concat_inputs = "".join(f"{v}{a}" for v, a in zip(v_labels, a_labels))
    filter_parts.append(
        f"{concat_inputs}concat=n={len(keep_segments)}:v=1:a=1[vout][aout]"
    )
    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        "-i", source_path,
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        "-max_muxing_queue_size", "4096",
        "-threads", "2",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"[jump_cutter] ffmpeg failed:\n{result.stderr[-2000:]}")
    return out_path
