"""
ai_director.py — LLM-powered "story-aware" clip selection + title/tag/SEO
generation with a robust Multi-API Fallback Engine (Groq -> Gemini -> OpenRouter -> Cohere).

Design goals
────────────
  1. 100% Uptime via Multi-API Fallback: Try Groq first, then Gemini, then
     OpenRouter, then Cohere. If all fail or no keys are set, app.py silently
     falls back to the existing offline math pipeline (clipper.py + analytics.py).
  2. Cheap first, smart second. We send a compact segment-level transcript digest
     to keep token usage low and latency short.
  3. Story-aware boundaries: Picks moments with hook -> build-up -> payoff shape.
"""

import os
import re
import json
from typing import List, Dict, Optional

FREE_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
    "groq/compound",
    "openai/gpt-oss-20b",
    "llama3-70b-8192",
    "llama-3.1-70b-versatile",
]
PRIMARY_GROQ_MODEL  = FREE_GROQ_MODELS[0]
FALLBACK_GROQ_MODEL = FREE_GROQ_MODELS[1]
MODEL_NAME          = PRIMARY_GROQ_MODEL
REQUEST_TIMEOUT  = 120.0        # seconds
MAX_TRANSCRIPT_CHARS = 12000   # keep context length reasonable

_TITLE_RULES = (
    "Generate longer, highly engaging YouTube Shorts titles (around 10-15 words). "
    "Do NOT give short 2-3 word titles. Write in Hindi (Devanagari). "
    "Each title MUST end with 3-4 highly relevant viral hashtags "
    "(e.g. #shorts #viral #trending #hindi). "
    "Hashtags are part of the title string, not a separate field."
)


# ---------------------------------------------------------------------------
# Provider Implementation Functions
# ---------------------------------------------------------------------------

def _call_groq(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """
    Call Groq API with Dynamic Free-Tier Model Routing.
    Iterates over FREE_GROQ_MODELS. If a model fails (400, 403, 404, 429, etc.),
    logs a warning and shifts to the next free model in the list.
    """
    from groq import Groq

    client = Groq(api_key=api_key, timeout=REQUEST_TIMEOUT)

    last_exc = None
    for model_name in FREE_GROQ_MODELS:
        try:
            print(f"[AIDirector] Trying Groq model: {model_name}...")
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.6,
                max_tokens=2800,
            )
            content = resp.choices[0].message.content
            if content and content.strip():
                return content
        except Exception as exc:
            last_exc = exc
            print(f"[AIDirector] ⚠️ Model {model_name} failed ({type(exc).__name__}: {exc}), shifting to next free model...")
            continue

    raise RuntimeError(f"All free Groq models in FREE_GROQ_MODELS failed. Last error: {last_exc}")


def _call_gemini(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """Call Google Gemini API (model: gemini-1.5-flash)."""
    import google.generativeai as genai
    genai.configure(api_key=api_key)

    # Try gemini-1.5-flash first, fallback to gemini-2.0-flash / gemini-pro
    for m_name in ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-pro"]:
        try:
            model = genai.GenerativeModel(
                model_name=m_name,
                system_instruction=system_prompt,
            )
            resp = model.generate_content(user_prompt)
            if resp.text:
                return resp.text
        except Exception:
            continue
    raise RuntimeError("Gemini models failed to respond")


def _call_openrouter(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """Call OpenRouter API via OpenAI client (model: meta-llama/llama-3.1-8b-instruct:free)."""
    from openai import OpenAI
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=REQUEST_TIMEOUT,
    )

    models_to_try = [
        "meta-llama/llama-3.1-8b-instruct:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "mistralai/mistral-7b-instruct:free",
    ]
    last_exc = None
    for model in models_to_try:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.6,
                max_tokens=2800,
            )
            return resp.choices[0].message.content
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"OpenRouter models failed. Last error: {last_exc}")


def _call_cohere(system_prompt: str, user_prompt: str, api_key: str) -> str:
    """Call Cohere API (model: command-r)."""
    import cohere
    try:
        co = cohere.ClientV2(api_key=api_key)
        resp = co.chat(
            model="command-r",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.6,
        )
        return resp.message.content[0].text
    except Exception as exc:
        # Fallback to legacy v1 client if v2 fails
        co = cohere.Client(api_key=api_key)
        resp = co.chat(
            model="command-r",
            preamble=system_prompt,
            message=user_prompt,
        )
        return resp.text


# ---------------------------------------------------------------------------
# Master Fallback Engine
# ---------------------------------------------------------------------------

def get_ai_response(
    system_prompt: str,
    user_prompt: str,
    keys_dict: Optional[dict] = None,
    auto_fallback: bool = True,
) -> Optional[str]:
    """
    Execute LLM prompt with multi-provider fallback.
    Priority order: 1. Groq -> 2. Gemini -> 3. OpenRouter -> 4. Cohere.

    Returns raw response string from the first successful API call, or None if all fail.
    """
    providers = []

    groq_key       = (keys_dict.get("groq") if keys_dict else None) or os.environ.get("GROQ_API_KEY")
    gemini_key     = (keys_dict.get("gemini") if keys_dict else None) or os.environ.get("GEMINI_API_KEY")
    openrouter_key = (keys_dict.get("openrouter") if keys_dict else None) or os.environ.get("OPENROUTER_API_KEY")
    cohere_key     = (keys_dict.get("cohere") if keys_dict else None) or os.environ.get("COHERE_API_KEY")

    if groq_key and groq_key.strip():
        providers.append(("Groq", _call_groq, groq_key.strip()))
    if gemini_key and gemini_key.strip():
        providers.append(("Gemini", _call_gemini, gemini_key.strip()))
    if openrouter_key and openrouter_key.strip():
        providers.append(("OpenRouter", _call_openrouter, openrouter_key.strip()))
    if cohere_key and cohere_key.strip():
        providers.append(("Cohere", _call_cohere, cohere_key.strip()))

    if not providers:
        print("[AIDirector] ⚠️ No API keys available for Groq, Gemini, OpenRouter, or Cohere.")
        return None

    if not auto_fallback:
        providers = providers[:1]

    for name, func, key in providers:
        try:
            print(f"[AIDirector] Attempting LLM request via {name}...")
            text = func(system_prompt, user_prompt, key)
            if text and text.strip():
                print(f"[AIDirector] ✅ Success via provider: {name}")
                return text
        except Exception as exc:
            print(f"[AIDirector] ⚠️  Provider '{name}' failed: {exc}")
            if auto_fallback and len(providers) > 1:
                print("[AIDirector] 🔄 Automatically shifting to next available API provider...")
            continue

    print("[AIDirector] ❌ All configured AI providers failed — falling back to math pipeline.")
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> Optional[dict]:
    """Pull the first {...} or [...] block out of a model response and parse it."""
    if not raw:
        return None
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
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


def chunk_transcript(transcript: dict, chunk_size: int = 1200, overlap: int = 100) -> List[str]:
    """
    Sliding Window Chunking Engine:
    Splits the full transcript into overlapping chunk digests (~chunk_size words each),
    carrying over `overlap` words to preserve context boundaries across windows without
    deleting any text.
    """
    segments = transcript.get("segments", [])
    if not segments:
        return []

    chunks: List[str] = []
    current_segs: List[dict] = []
    current_words = 0

    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        word_count = len(text.split())
        current_segs.append(seg)
        current_words += word_count

        if current_words >= chunk_size:
            lines = [
                f"{s.get('start', 0.0):.1f}-{s.get('end', 0.0):.1f} | {s.get('text', '').strip()}"
                for s in current_segs
            ]
            chunks.append("\n".join(lines))

            # Carry over overlap words to next chunk
            overlap_accum = 0
            overlap_start_idx = len(current_segs)
            for j in range(len(current_segs) - 1, -1, -1):
                seg_wc = len(current_segs[j].get("text", "").split())
                overlap_accum += seg_wc
                overlap_start_idx = j
                if overlap_accum >= overlap:
                    break

            current_segs = current_segs[overlap_start_idx:]
            current_words = sum(len(s.get("text", "").split()) for s in current_segs)

    if current_segs:
        lines = [
            f"{s.get('start', 0.0):.1f}-{s.get('end', 0.0):.1f} | {s.get('text', '').strip()}"
            for s in current_segs
        ]
        chunks.append("\n".join(lines))

    return chunks


# ---------------------------------------------------------------------------
# Main Entry Points
# ---------------------------------------------------------------------------

def ai_select_and_refine_clips(
    transcript: dict,
    clip_duration: int = 45,
    top_n: int = 5,
    vibe: str = "🚀 General Viral",
    keys_dict: Optional[dict] = None,
    auto_fallback: bool = True,
) -> Optional[List[Dict]]:
    """
    Select top_n viral moments using Sliding Window Chunking across full transcripts.
    """
    total_duration = transcript.get("duration", 0)
    chunks = chunk_transcript(transcript, chunk_size=1200, overlap=100)
    if not chunks:
        return None

    print(f"[AIDirector] 🧩 Processing {len(chunks)} transcript chunk(s) via Sliding Window Chunking...")

    lo = max(20, clip_duration - 15)
    hi = min(75, clip_duration + 15)

    vibe_guidance = {
        "🚀 General Viral": "Prioritise universally shareable moments — curiosity hooks, surprise reveals, emotional peaks.",
        "🗿 Sigma / Motivational": "Strictly look for Sigma / motivational moments — cold hard truths, discipline, grind mindset.",
        "😂 Comedy / Roast": "Strictly look for comedy / roast moments — punchlines, savage comebacks, witty banter.",
        "🧠 Educational / Podcast": "Strictly look for educational / podcast moments — clear explanations, surprising facts.",
    }.get(vibe, "Prioritise shareable viral moments with a clear hook and payoff.")

    system_prompt = (
        "You are a viral short-form video editor (like Opus Clip / Vizard.ai) "
        "who cuts long Hindi/Hinglish videos into vertical Reels/Shorts. "
        "You are given a section of the transcript as timestamped segments. "
        f"CONTENT VIBE (STRICT): {vibe}. {vibe_guidance} "
        "Find moments with a hook in the first 3-5 seconds, build-up, and clear payoff. "
        f"TITLE RULES: {_TITLE_RULES}"
    )

    master_raw_clips: List[Dict] = []

    for idx, digest in enumerate(chunks):
        print(f"[AIDirector] Analyzing chunk {idx + 1}/{len(chunks)}...")
        user_prompt = (
            f"Video duration: {total_duration:.1f}s\n"
            f"Target clip length: {lo}-{hi} seconds (aim near {clip_duration}s).\n"
            f"Find up to {top_n} top viral clips from this transcript chunk.\n\n"
            "Transcript segments (start-end seconds | text):\n"
            f"{digest}\n\n"
            f"TITLE RULES (STRICT): {_TITLE_RULES}\n\n"
            "Respond with ONLY a JSON array (no markdown fences), sorted best-first:\n"
            "[\n"
            "  {\n"
            '    "start": <float seconds>,\n'
            '    "end": <float seconds>,\n'
            '    "virality_score": <int 0-100>,\n'
            '    "reasoning": "<one short line, in Hindi, on why this hooks viewers>",\n'
            '    "titles": [\n'
            '      "<10-15 word Hindi title ending with #shorts #viral #trending #hindi>",\n'
            '      "<title 2>",\n'
            '      "<title 3>"\n'
            "    ],\n"
            '    "tags": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]\n'
            "  }\n"
            "]"
        )

        raw = get_ai_response(system_prompt, user_prompt, keys_dict=keys_dict, auto_fallback=auto_fallback)
        if not raw:
            continue

        parsed = _extract_json(raw)
        if isinstance(parsed, list):
            master_raw_clips.extend(parsed)

    if not master_raw_clips:
        print("[AIDirector] ⚠️ No valid clips extracted from any transcript chunks.")
        return None

    clean: List[Dict] = []
    for item in master_raw_clips:
        try:
            start = float(item["start"])
            end   = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue
        start = max(0.0, start)
        end   = min(end, total_duration) if total_duration else end
        if end - start < 15:
            continue

        titles = _normalize_titles(item.get("titles"), limit=3)
        tags   = [str(t).strip().lstrip("#") for t in (item.get("tags") or []) if str(t).strip()][:6]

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
        return None

    clean.sort(key=lambda c: c["virality_score"], reverse=True)
    selected: List[Dict] = []
    for c in clean:
        overlaps = any(not (c["end"] <= s["start"] or c["start"] >= s["end"]) for s in selected)
        if not overlaps:
            selected.append(c)
        if len(selected) == top_n:
            break

    print(f"[AIDirector] ✅ Selected top {len(selected)} highest-scoring AI clips from all chunks.")
    return selected if selected else None


def ai_titles_tags_for_clip(
    clip_text: str,
    language: str = "Hindi",
    titles_count: int = 3,
    tags_count: int = 5,
    keys_dict: Optional[dict] = None,
    auto_fallback: bool = True,
) -> Optional[Dict]:
    """
    Generate clickbait titles + SEO tags for one clip using Multi-API Fallback.
    """
    if not clip_text.strip():
        return None

    system_prompt = (
        "You write viral YouTube Shorts/Reels titles and SEO tags for Hindi content creators. "
        f"{_TITLE_RULES} Max 1 emoji per title. Tags field is separate short keywords WITHOUT #."
    )
    user_prompt = (
        f"Clip transcript:\n\"\"\"{clip_text[:2000]}\"\"\"\n\n"
        f"TITLE RULES (STRICT): {_TITLE_RULES}\n\n"
        f"Respond with ONLY JSON:\n"
        "{\n"
        f'  "titles": ["<title 1>", "<title 2>", "<title 3>"],\n'
        f'  "tags": [<{tags_count} short SEO keywords, no # symbol>]\n'
        "}"
    )

    raw = get_ai_response(system_prompt, user_prompt, keys_dict=keys_dict, auto_fallback=auto_fallback)
    if not raw:
        return None

    parsed = _extract_json(raw)
    if not isinstance(parsed, dict):
        return None

    titles = _normalize_titles(parsed.get("titles"), limit=titles_count)
    tags   = [str(t).strip().lstrip("#") for t in (parsed.get("tags") or []) if str(t).strip()][:tags_count]

    if not titles:
        return None

    return {"titles": titles, "tags": tags}

