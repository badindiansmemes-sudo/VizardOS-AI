"""
ai_director.py — LLM-powered "story-aware" clip selection + title/tag/SEO
generation, using Groq (Llama 3.3 70B).  This is the module that pushes the
pipeline from "math finds a loud 45s window" to "AI understands the video
and finds the moment that actually tells a story" — the Vizard.ai / Opus
Clip style upgrade.

Design goals
────────────
  1. NEVER break the pipeline. If GROQ_API_KEY is missing, the groq package
     isn't installed, the API times out, or the model returns garbage —
     every function here returns None and app.py silently falls back to
     the existing math pipeline (clipper.py + analytics.py). Nothing about
     the old offline path is removed.
  2. Cheap first, smart second. The math scorer in clipper.py still runs
     first (free, instant) to produce candidate windows. We only send a
     compact, segment-level transcript to Groq — not raw audio, not every
     word-level timestamp — to keep token usage low and latency short.
  3. Boundaries snap to real sentence/segment edges (never mid-word cuts),
     and the model is asked to pick moments with a hook → build-up → payoff
     shape instead of just "busy" speech.

Environment
───────────
  GROQ_API_KEY must be set as an environment variable (never hardcode it —
  see the security note in downloader.py history / prior pipeline review).

Public API
──────────
  ai_select_and_refine_clips(transcript, clip_duration, top_n, vibe) -> list[dict] | None
  ai_titles_tags_for_clip(clip_text, language="Hindi")          -> dict | None
"""

import os
import re
import json
from typing import List, Dict, Optional

MODEL_NAME       = "llama-3.3-70b-versatile"
REQUEST_TIMEOUT  = 45          # seconds — never let one clip stall the whole run
MAX_TRANSCRIPT_CHARS = 12000   # keep the segment digest well under context limits

# Shared title-generation rules for YouTube Shorts (embedded hashtags in title)
_TITLE_RULES = (
    "Generate longer, highly engaging YouTube Shorts titles (around 10-15 words). "
    "Do NOT give short 2-3 word titles. Write in Hindi (Devanagari). "
    "Each title MUST end with 3-4 highly relevant viral hashtags "
    "(e.g. #shorts #viral #trending #hindi). "
    "Hashtags are part of the title string, not a separate field."
)

_client = None
_disabled_reason: Optional[str] = None  # sticky — avoid re-trying a dead key every clip


def _get_client():
    """Lazily create the Groq client. Returns None (and remembers why) on any failure.

    Hot-swap aware: if GROQ_API_KEY was missing earlier but is now present
    (e.g. pasted into the Gradio UI mid-session), clear the sticky disable
    flag and initialise a fresh client.
    """
    global _client, _disabled_reason

    api_key = os.environ.get("GROQ_API_KEY")

    # Allow hot-swapping a key from the UI after an earlier "missing key" disable.
    if api_key and _disabled_reason and "GROQ_API_KEY" in _disabled_reason:
        _disabled_reason = None
        _client = None

    if _disabled_reason:
        return None
    if _client is not None:
        return _client

    if not api_key:
        _disabled_reason = "GROQ_API_KEY not set in environment"
        print(f"[AIDirector] ⚠️  {_disabled_reason} — falling back to math-only pipeline.")
        return None

    try:
        from groq import Groq
        _client = Groq(api_key=api_key)
        print("[AIDirector] ✅ Groq client ready.")
        return _client
    except ImportError:
        _disabled_reason = "groq package not installed (pip install groq)"
        print(f"[AIDirector] ⚠️  {_disabled_reason} — falling back to math-only pipeline.")
        return None
    except Exception as exc:
        _disabled_reason = f"Groq client init failed: {exc}"
        print(f"[AIDirector] ⚠️  {_disabled_reason} — falling back to math-only pipeline.")
        return None


def _extract_json(raw: str) -> Optional[dict]:
    """Pull the first {...} or [...] block out of a model response and parse it."""
    if not raw:
        return None
    raw = raw.strip()
    # Strip markdown code fences if the model wrapped its JSON
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Fallback: find the outermost bracket pair
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = raw.find(open_c)
        end   = raw.rfind(close_c)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _normalize_titles(raw_titles, limit: int = 3) -> List[str]:
    """Keep full-length title strings (10-15 words + hashtags); drop empties."""
    out: List[str] = []
    for t in raw_titles or []:
        title = str(t).strip().strip('"').strip("'")
        if title:
            out.append(title)
        if len(out) >= limit:
            break
    return out


def _digest_segments(transcript: dict) -> str:
    """Compact 'index | start-end | text' digest of the transcript segments,
    truncated to MAX_TRANSCRIPT_CHARS so long videos still fit the context."""
    lines = []
    for i, seg in enumerate(transcript.get("segments", [])):
        text = seg.get("text", "").strip()
        if not text:
            continue
        lines.append(f"{i} | {seg['start']:.1f}-{seg['end']:.1f} | {text}")
    digest = "\n".join(lines)
    if len(digest) > MAX_TRANSCRIPT_CHARS:
        digest = digest[:MAX_TRANSCRIPT_CHARS] + "\n…(truncated)"
    return digest


# ---------------------------------------------------------------------------
# Main entry point — AI clip selection + refinement
# ---------------------------------------------------------------------------

def ai_select_and_refine_clips(
    transcript: dict,
    clip_duration: int = 45,
    top_n: int = 5,
    vibe: str = "🚀 General Viral",
) -> Optional[List[Dict]]:
    """
    Ask Groq to pick the top_n most "complete story" moments in the full
    transcript, each ~clip_duration seconds (28-62s tolerance so it can snap
    to a real sentence boundary instead of an arbitrary cutoff), and to
    write titles/tags/reasoning for each one in the same pass.

    Returns a list of dicts (best first), or None on any failure:
      {
        "start": float, "end": float,
        "virality_score": int (0-100),
        "reasoning": str,                 # why this moment works, 1 line
        "titles": [str, str, str],        # Hindi YouTube Shorts titles (10-15 words + hashtags)
        "tags": [str, ...],               # SEO keywords/hashtags (no #)
      }
    """
    client = _get_client()
    if client is None:
        return None

    total_duration = transcript.get("duration", 0)
    digest = _digest_segments(transcript)
    if not digest.strip():
        return None

    lo = max(20, clip_duration - 15)
    hi = min(75, clip_duration + 15)

    vibe_guidance = {
        "🚀 General Viral": (
            "Prioritise universally shareable moments — curiosity hooks, "
            "surprise reveals, emotional peaks, and punchy one-liners that "
            "stop the scroll for a broad audience."
        ),
        "🗿 Sigma / Motivational": (
            "Strictly look for Sigma / motivational moments — cold hard truths, "
            "discipline talks, grind mindset, self-respect flexes, and "
            "inspirational payoff lines. Skip jokes and fluff."
        ),
        "😂 Comedy / Roast": (
            "Strictly look for comedy / roast moments — punchlines, savage "
            "comebacks, awkward fails, witty banter, and laugh-out-loud beats. "
            "Skip serious lectures."
        ),
        "🧠 Educational / Podcast": (
            "Strictly look for educational / podcast moments — clear explanations, "
            "surprising facts, actionable tips, and insightful takeaways that "
            "teach something in under a minute."
        ),
    }.get(vibe, (
        "Prioritise universally shareable viral moments with a clear hook "
        "and payoff."
    ))

    system_prompt = (
        "You are a viral short-form video editor (like Opus Clip / Vizard.ai) "
        "who cuts long Hindi/Hinglish videos into vertical Reels/Shorts. "
        "You are given the full transcript as timestamped segments. "
        f"CONTENT VIBE (STRICT): {vibe}. {vibe_guidance} "
        "Find the moments that work as a STANDALONE story: a hook in the first "
        "3-5 seconds, a build-up, and a clear payoff/punchline/emotional peak — "
        "not just the moment with the most words. Prefer segment boundaries "
        "that fall on natural sentence breaks in the transcript you were given; "
        "never invent a timestamp that isn't implied by the given segments. "
        f"You MUST return EXACTLY {top_n} clips. If there are not enough "
        "'perfect' standalone stories matching this vibe, lower your criteria "
        f"slightly but stay on-tone until you have exactly {top_n} clips. "
        f"TITLE RULES: {_TITLE_RULES}"
    )

    user_prompt = (
        f"Video duration: {total_duration:.1f}s\n"
        f"Target clip length: {lo}-{hi} seconds (aim near {clip_duration}s).\n"
        f"Pick the top {top_n} non-overlapping clips.\n\n"
        "Transcript segments (index | start-end seconds | text):\n"
        f"{digest}\n\n"
        f"TITLE RULES (STRICT): {_TITLE_RULES}\n\n"
        "Respond with ONLY a JSON array (no prose, no markdown fences), "
        f"sorted best-first, of EXACTLY {top_n} objects (you must not return fewer):\n"
        "[\n"
        "  {\n"
        '    "start": <float seconds>,\n'
        '    "end": <float seconds>,\n'
        '    "virality_score": <int 0-100>,\n'
        '    "reasoning": "<one short line, in Hindi, on why this will hook viewers>",\n'
        '    "titles": [\n'
        '      "<10-15 word Hindi title ending with #shorts #viral #trending #hindi>",\n'
        '      "<title 2 same format>",\n'
        '      "<title 3 same format>"\n'
        "    ],\n"
        '    "tags": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]\n'
        "  }\n"
        "]"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.6,
            max_tokens=2800,
            timeout=REQUEST_TIMEOUT,
        )
        raw = response.choices[0].message.content
    except Exception as exc:
        print(f"[AIDirector] ⚠️  Groq request failed: {exc} — falling back to math pipeline.")
        return None

    parsed = _extract_json(raw)
    if not isinstance(parsed, list) or not parsed:
        print("[AIDirector] ⚠️  Could not parse a clip list from Groq's response — falling back.")
        return None

    # ── Validate + clamp every candidate ─────────────────────────────────────
    clean: List[Dict] = []
    for item in parsed:
        try:
            start = float(item["start"])
            end   = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue
        start = max(0.0, start)
        end   = min(end, total_duration) if total_duration else end
        if end - start < 15:      # too short to be a usable clip — skip
            continue

        titles = _normalize_titles(item.get("titles"), limit=3)
        tags   = item.get("tags") or []
        tags   = [str(t).strip().lstrip("#") for t in tags if str(t).strip()][:6]

        try:
            vscore = int(item.get("virality_score", 0))
            vscore = max(0, min(100, vscore))
        except (TypeError, ValueError):
            vscore = 0

        clean.append({
            "start":          round(start, 2),
            "end":            round(end, 2),
            "virality_score": vscore,
            "reasoning":      str(item.get("reasoning", "")).strip(),
            "titles":         titles,
            "tags":           tags,
        })

    if not clean:
        print("[AIDirector] ⚠️  Groq returned no usable clips — falling back to math pipeline.")
        return None

    # ── Drop overlaps, keep best-scoring first (greedy, same rule as clipper.py) ─
    clean.sort(key=lambda c: c["virality_score"], reverse=True)
    selected: List[Dict] = []
    for c in clean:
        overlaps = any(not (c["end"] <= s["start"] or c["start"] >= s["end"]) for s in selected)
        if not overlaps:
            selected.append(c)
        if len(selected) == top_n:
            break

    print(f"[AIDirector] ✅ Groq selected {len(selected)} AI-refined clip(s).")
    return selected if selected else None


# ---------------------------------------------------------------------------
# Lightweight per-clip title/tag generator (used when clip boundaries were
# already chosen by the math pipeline, e.g. AI selection failed but we still
# want AI-quality titles for the math-chosen windows).
# ---------------------------------------------------------------------------

def ai_titles_tags_for_clip(
    clip_text: str,
    language: str = "Hindi",
    titles_count: int = 3,
    tags_count: int = 5,
) -> Optional[Dict]:
    """
    Generate clickbait titles + SEO tags for one clip's raw transcript text.
    Cheaper/faster than ai_select_and_refine_clips — one clip, no boundary
    reasoning. Returns None on any failure so the caller can fall back to
    analytics.generate_clickbait_titles().
    """
    client = _get_client()
    if client is None or not clip_text.strip():
        return None

    system_prompt = (
        "You write viral YouTube Shorts/Reels titles and SEO tags for Hindi "
        "content creators. "
        f"{_TITLE_RULES} "
        "Max 1 emoji per title. Tags field is separate short keywords WITHOUT #."
    )
    user_prompt = (
        f"Clip transcript:\n\"\"\"{clip_text[:2000]}\"\"\"\n\n"
        f"TITLE RULES (STRICT): {_TITLE_RULES}\n\n"
        f"Respond with ONLY JSON (no markdown fences):\n"
        "{\n"
        f'  "titles": [\n'
        f'    "<10-15 word Hindi title ending with #shorts #viral #trending #hindi>",\n'
        f'    "<title 2 same format>",\n'
        f'    "<title 3 same format>"\n'
        "  ],\n"
        f'  "tags": [<{tags_count} short SEO keywords, no # symbol>]\n'
        "}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=900,
            timeout=REQUEST_TIMEOUT,
        )
        raw = response.choices[0].message.content
    except Exception as exc:
        print(f"[AIDirector] ⚠️  Groq title request failed: {exc}")
        return None

    parsed = _extract_json(raw)
    if not isinstance(parsed, dict):
        return None

    titles = _normalize_titles(parsed.get("titles"), limit=titles_count)
    tags   = [str(t).strip().lstrip("#") for t in (parsed.get("tags") or []) if str(t).strip()][:tags_count]

    if not titles:
        return None

    return {"titles": titles, "tags": tags}
