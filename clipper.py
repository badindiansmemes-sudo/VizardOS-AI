"""
clipper.py — Pure-math smart clip selection.

Strategy:
  1. Score every 30-second window in the transcript using:
       - Dialogue Density  : words spoken per second in the window
       - Hook Word Boost   : bonus for hook words in the opening 5 s
       - WPM Normalisation : prefer 130-180 WPM (natural, energetic speech)
  2. find_best_clip()  — returns the single highest-scoring window.
  3. find_top_clips()  — returns the Top-N non-overlapping windows,
                         sorted by score descending. Used for multi-clip output.

No LLM, no external API — only lists, counters, and a sliding-window average.
"""

import re
from typing import List, Dict, Tuple, Optional

# ---------------------------------------------------------------------------
# Configurable constants
# ---------------------------------------------------------------------------

CLIP_MIN_DURATION = 30       # seconds
CLIP_MAX_DURATION = 60       # seconds
HOOK_WINDOW       = 5.0      # seconds — extra weight for hooks near the start
IDEAL_WPM_LOW     = 130
IDEAL_WPM_HIGH    = 180

# Hook words that signal engaging / viral content
HOOK_WORDS: set[str] = {
    "secret", "wait", "look", "stop", "never", "always", "truth",
    "shocking", "insane", "crazy", "unbelievable", "mistake", "wrong",
    "hack", "tip", "trick", "fact", "proof", "real", "hidden",
    "nobody", "everybody", "viral", "boom", "wow", "omg", "surprise",
    "incredible", "revealed", "exposed", "warning", "important",
    # Hindi viral hook words
    "सुनो", "रुको", "गलती", "राज़", "सच", "रहस्य", "चौंकाने",
    "हमेशा", "कभी", "ध्यान", "खतरनाक", "वायरल", "पाप", "धर्म",
    "भगवान", "जरूर", "क्या", "क्यों", "कैसे",
}


def _normalise(word: str) -> str:
    return re.sub(r"[^\wऀ-ॿ]", "", word.lower())


def _count_hooks(words: List[Dict]) -> int:
    return sum(1 for w in words if _normalise(w["word"]) in HOOK_WORDS)


def _wpm_score(word_count: int, duration: float) -> float:
    """Returns 0-1: peaks at IDEAL_WPM range, falls off outside it."""
    if duration <= 0:
        return 0.0
    wpm = (word_count / duration) * 60
    if IDEAL_WPM_LOW <= wpm <= IDEAL_WPM_HIGH:
        return 1.0
    elif wpm < IDEAL_WPM_LOW:
        return max(0.0, wpm / IDEAL_WPM_LOW)
    else:
        # Penalise very fast speech (hard to read subtitles)
        return max(0.0, 1.0 - (wpm - IDEAL_WPM_HIGH) / IDEAL_WPM_HIGH)


def _score_all_windows(
    all_words: List[Dict],
    total_duration: float,
    clip_duration: float,
    step: float = 1.0,
) -> List[Tuple[float, float, float]]:
    """
    Internal helper: slide a window across the transcript and score every
    position. Returns a list of (score, start, end) sorted best-first.
    """
    scored: List[Tuple[float, float, float]] = []

    t = 0.0
    while t + clip_duration <= total_duration + step:
        win_start = t
        win_end   = t + clip_duration

        win_words = [w for w in all_words if win_start <= w["start"] < win_end]

        if not win_words:
            t += step
            continue

        actual_duration = win_end - win_start

        # ── Dialogue Density (0-1) ──────────────────────────────────────────
        density = min(1.0, len(win_words) / (actual_duration * 4.0))

        # ── WPM Score (0-1) ─────────────────────────────────────────────────
        wpm_s = _wpm_score(len(win_words), actual_duration)

        # ── Hook Word Boost ─────────────────────────────────────────────────
        hook_words = [w for w in win_words if w["start"] < win_start + HOOK_WINDOW]
        hook_count = _count_hooks(hook_words)
        hook_boost = min(1.0, hook_count * 0.25)

        # ── Composite Score — density 40%, WPM 30%, hooks 30% ───────────────
        score = 0.40 * density + 0.30 * wpm_s + 0.30 * hook_boost
        scored.append((score, round(win_start, 3), round(min(win_end, total_duration), 3)))

        t += step

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def find_best_clip(
    transcript: dict,
    clip_duration: int = 45,
) -> Tuple[float, float]:
    """
    Find the single best clip window of `clip_duration` seconds.

    Args:
        transcript:    Output dict from transcriber.transcribe().
        clip_duration: Target clip length in seconds (clamped to [30, 60]).

    Returns:
        (start_sec, end_sec) as floats.
    """
    clips = find_top_clips(transcript, clip_duration=clip_duration, top_n=1)
    return (clips[0][0], clips[0][1])


def find_top_clips(
    transcript: dict,
    clip_duration: int = 45,
    top_n: int = 3,
) -> List[Tuple[float, float, float]]:
    """
    Find the Top-N non-overlapping clip windows, ranked by score.

    Uses a greedy selection strategy:
      1. Score every 1-second-step window (via _score_all_windows).
      2. Pick the highest-scoring window → add to results.
      3. Suppress all windows that overlap with any already-picked window
         (overlap = their intervals share any second).
      4. Repeat until top_n clips are collected or candidates are exhausted.

    Args:
        transcript:    Output dict from transcriber.transcribe().
        clip_duration: Target clip length in seconds (clamped to [30, 60]).
        top_n:         Number of non-overlapping clips to return (default 3).

    Returns:
        List of (start_sec, end_sec, score) tuples, sorted best-first.
        May contain fewer than top_n entries if the video is short.
    """
    clip_duration = float(max(CLIP_MIN_DURATION, min(CLIP_MAX_DURATION, clip_duration)))

    # Flatten all words
    all_words: List[Dict] = []
    for seg in transcript.get("segments", []):
        all_words.extend(seg.get("words", []))

    if not all_words:
        # Graceful fallback: evenly spaced clips from the start
        total = transcript.get("duration", clip_duration * top_n)
        results = []
        for i in range(top_n):
            s = i * clip_duration
            e = min(s + clip_duration, total)
            if s < total:
                results.append((s, e, 0.0))
        return results

    total_duration = transcript.get("duration", all_words[-1]["end"])
    candidates     = _score_all_windows(all_words, total_duration, clip_duration)

    selected: List[Tuple[float, float, float]] = []  # (start, end, score)

    for score, start, end in candidates:
        # Check overlap against already-selected clips
        overlaps = any(
            not (end <= sel_start or start >= sel_end)
            for sel_start, sel_end, _ in selected
        )
        if not overlaps:
            selected.append((start, end, round(score, 4)))
        if len(selected) == top_n:
            break

    # If video is too short to fill top_n, we return what we have
    return selected


def get_clip_words(transcript: dict, start: float, end: float) -> List[Dict]:
    """Return words that fall within [start, end] — used for subtitle rendering."""
    all_words: List[Dict] = []
    for seg in transcript.get("segments", []):
        all_words.extend(seg.get("words", []))
    return [w for w in all_words if start <= w["start"] < end]


def get_clip_segments(transcript: dict, start: float, end: float) -> List[Dict]:
    """Return transcript segments that overlap with [start, end]."""
    result = []
    for seg in transcript.get("segments", []):
        if seg["end"] <= start or seg["start"] >= end:
            continue
        # Trim segment to clip bounds and re-zero timestamps
        trimmed = {
            "start": round(max(seg["start"], start) - start, 3),
            "end":   round(min(seg["end"],   end)   - start, 3),
            "text":  seg["text"],
            "words": [
                {**w, "start": round(w["start"] - start, 3),
                       "end":   round(w["end"]   - start, 3)}
                for w in seg.get("words", [])
                if start <= w["start"] < end
            ],
        }
        result.append(trimmed)
    return result
