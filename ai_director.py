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
    "STRICT VIRAL TITLE FORMAT RULES (VIZARD-STYLE HINDI CLICKBAIT):\n"
    "1. Write in Hindi (Devanagari script).\n"
    "2. Titles MUST invoke intense curiosity and high CTR, using high-converting formats like:\n"
    "   - 'क्या [Topic] सच है? हैरान कर देने वाला सच #shorts #viral #trending'\n"
    "   - '[Topic] की असली वजह जानकर दंग रह जाएंगे आप #shorts #viral #trending'\n"
    "   - 'यह सच जानकर होश उड़ जाएंगे आपके! 😱 #shorts #viral #trending'\n"
    "3. Keep title length strictly UNDER 60 CHARACTERS for maximum readability on mobile.\n"
    "4. Append 3-4 viral hashtags at the end (#shorts #viral #trending #hindi)."
)


def _parse_keys(raw: Optional[str]) -> List[str]:
    """Parse comma/newline separated API keys into a clean list of non-empty strings."""
    if not raw:
        return []
    return [k.strip() for k in raw.replace("\n", ",").split(",") if k.strip()]


# ---------------------------------------------------------------------------
# Provider Implementation Functions
# ---------------------------------------------------------------------------

def _call_groq(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Groq API with multi-key rotation and free-tier model routing."""
    from groq import Groq

    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        client = Groq(api_key=key, timeout=REQUEST_TIMEOUT)
        for model_name in FREE_GROQ_MODELS:
            try:
                print(f"[AIDirector] Groq (Key {k_idx}/{len(api_keys)}) -> Model: {model_name}...")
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
                print(f"[AIDirector] ⚠️ Groq Key {k_idx} ({model_name}) failed ({type(exc).__name__}: {exc}), trying next...")
                continue
    raise RuntimeError(f"All Groq keys/models failed. Last error: {last_exc}")


def _call_gemini(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Google Gemini API with multi-key rotation targeting gemini-3.6-flash."""
    import google.generativeai as genai

    last_exc = None
    gemini_models = ["gemini-3.6-flash", "gemini-2.0-flash"]
    for k_idx, key in enumerate(api_keys, start=1):
        genai.configure(api_key=key)
        for m_name in gemini_models:
            try:
                print(f"[AIDirector] Gemini (Key {k_idx}/{len(api_keys)}) -> Model: {m_name}...")
                model = genai.GenerativeModel(
                    model_name=m_name,
                    system_instruction=system_prompt,
                )
                resp = model.generate_content(user_prompt)
                if resp and resp.text:
                    return resp.text
            except Exception as exc:
                last_exc = exc
                print(f"[AIDirector] ⚠️ Gemini Key {k_idx} ({m_name}) failed ({type(exc).__name__}: {exc}), trying next...")
                continue
    raise RuntimeError(f"All Gemini keys failed. Last error: {last_exc}")


def _call_openrouter(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call OpenRouter API with multi-key rotation prioritizing elite frontier reasoning models."""
    from openai import OpenAI

    models_to_try = [
        "nvidia/nemotron-3-ultra",
        "nvidia/nemotron-3-super",
        "thinkingmachines/inkling",
        "zai/glm-5.2",
        "poolside/laguna-xs-2.1",
        "cohere/north-mini-code",
        "minimax/m2.7",
        "google/gemma-4-27b",
        "openrouter/auto",
    ]
    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=key,
            timeout=REQUEST_TIMEOUT,
        )
        for model in models_to_try:
            try:
                print(f"[AIDirector] OpenRouter (Key {k_idx}/{len(api_keys)}) -> Model: {model}...")
                resp = client.chat.completions.create(
                    model=model,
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
                print(f"[AIDirector] ⚠️ Primary top-tier model hit rate limit, promoting next elite model in queue... ({model} failed: {exc})")
                continue
    raise RuntimeError(f"All OpenRouter keys/models failed. Last error: {last_exc}")


def _call_together(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Together AI API with multi-key rotation."""
    from openai import OpenAI

    models = [
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    ]
    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        client = OpenAI(
            base_url="https://api.together.xyz/v1",
            api_key=key,
            timeout=REQUEST_TIMEOUT,
        )
        for m in models:
            try:
                print(f"[AIDirector] Together AI (Key {k_idx}/{len(api_keys)}) -> Model: {m}...")
                resp = client.chat.completions.create(
                    model=m,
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
                continue
    raise RuntimeError(f"All Together AI keys failed. Last error: {last_exc}")


def _call_cerebras(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Cerebras API with multi-key rotation."""
    from openai import OpenAI

    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        client = OpenAI(
            base_url="https://api.cerebras.ai/v1",
            api_key=key,
            timeout=REQUEST_TIMEOUT,
        )
        for m in ["llama3.1-70b", "llama3.1-8b"]:
            try:
                print(f"[AIDirector] Cerebras (Key {k_idx}/{len(api_keys)}) -> Model: {m}...")
                resp = client.chat.completions.create(
                    model=m,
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
                continue
    raise RuntimeError(f"All Cerebras keys failed. Last error: {last_exc}")


def _call_github(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call GitHub Models API with multi-key rotation."""
    from openai import OpenAI

    models = ["meta-llama-3.1-70b-instruct", "gpt-4o-mini"]
    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        client = OpenAI(
            base_url="https://models.inference.ai.azure.com",
            api_key=key,
            timeout=REQUEST_TIMEOUT,
        )
        for m in models:
            try:
                print(f"[AIDirector] GitHub Models (Key {k_idx}/{len(api_keys)}) -> Model: {m}...")
                resp = client.chat.completions.create(
                    model=m,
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
                continue
    raise RuntimeError(f"All GitHub Models keys failed. Last error: {last_exc}")


def _call_cloudflare(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Cloudflare Workers AI with multi-key rotation."""
    import urllib.request

    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        parts = key.split(":")
        account_id = parts[0] if len(parts) > 1 else os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        token = parts[1] if len(parts) > 1 else parts[0]

        if not account_id or not token:
            continue

        url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/meta/llama-3.1-8b-instruct"
        req = urllib.request.Request(
            url,
            data=json.dumps({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            }).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            print(f"[AIDirector] Cloudflare AI (Key {k_idx}/{len(api_keys)})...")
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
                text = res_data.get("result", {}).get("response", "")
                if text and text.strip():
                    return text
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"All Cloudflare AI keys failed. Last error: {last_exc}")


def _call_cohere(system_prompt: str, user_prompt: str, api_keys: List[str]) -> str:
    """Call Cohere API with multi-key rotation."""
    import cohere

    last_exc = None
    for k_idx, key in enumerate(api_keys, start=1):
        try:
            print(f"[AIDirector] Cohere (Key {k_idx}/{len(api_keys)})...")
            co = cohere.ClientV2(api_key=key)
            resp = co.chat(
                model="command-r",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = resp.message.content[0].text
            if text and text.strip():
                return text
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"All Cohere keys failed. Last error: {last_exc}")


def _call_ollama(system_prompt: str, user_prompt: str, ollama_endpoint: str = "http://localhost:11434") -> str:
    """Call local Ollama endpoint (http://localhost:11434/api/generate) as local fallback."""
    import urllib.request

    url = f"{ollama_endpoint.rstrip('/')}/api/generate"
    payload = {
        "model": "llama3",
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        print(f"[AIDirector] 🦙 Attempting Local Ollama Fallback -> {url}...")
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            res_data = json.loads(resp.read().decode("utf-8"))
            response_text = res_data.get("response", "")
            if response_text and response_text.strip():
                return response_text
    except Exception as exc:
        print(f"[AIDirector] ⚠️ Local Ollama call failed ({exc}).")
        raise RuntimeError(f"Ollama local fallback failed: {exc}")
    raise RuntimeError("Ollama returned empty response.")


def generate_seo_metadata_file(
    title: str,
    reasoning: str = "",
    tags: Optional[List[str]] = None,
    virality_score: int = 85,
    out_metadata_path: str = "",
) -> str:
    """
    Generate an optimized metadata.txt file in the output folder containing:
    - Optimized YouTube Shorts Title
    - Short engaging description
    - Virality score
    - 5-7 trending hashtags (#shorts #viral #trending #podcast #hindi #fyp #shortsfeed)
    """
    clean_tags = [str(t).strip().lstrip("#") for t in (tags or []) if str(t).strip()]
    if not clean_tags:
        clean_tags = ["shorts", "viral", "trending", "podcast", "hindi", "fyp", "shortsfeed"]

    hashtag_str = " ".join([f"#{t}" for t in clean_tags[:7]])
    if "#shorts" not in hashtag_str.lower():
        hashtag_str += " #shorts #viral #trending"

    clean_title = (title or "").strip().strip('"').strip("'")
    if not clean_title:
        clean_title = "Dekho Kya Hua #shorts #viral #trending"

    content = (
        "==================================================\n"
        "YOUTUBE SHORTS METADATA & SEO\n"
        "==================================================\n"
        f"TITLE:\n{clean_title}\n\n"
        f"DESCRIPTION:\n{reasoning if reasoning else clean_title}\n\n"
        f"VIRALITY SCORE: {virality_score}/100\n\n"
        f"HASHTAGS:\n{hashtag_str}\n"
        "==================================================\n"
    )

    if out_metadata_path:
        try:
            os.makedirs(os.path.dirname(out_metadata_path), exist_ok=True)
            with open(out_metadata_path, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"[AIDirector] 📄 SEO metadata saved: {out_metadata_path}")
        except Exception as exc:
            print(f"[AIDirector] ⚠️ Could not write metadata file: {exc}")

    return content


# ---------------------------------------------------------------------------
# Master Fallback Engine
# ---------------------------------------------------------------------------

def get_ai_response(
    system_prompt: str,
    user_prompt: str,
    keys_dict: Optional[dict] = None,
    auto_fallback: bool = True,
    enable_ollama_fallback: bool = False,
) -> Optional[str]:
    """
    Execute LLM prompt with multi-key rotation and multi-provider fallback.
    Supported providers: Groq, Gemini, OpenRouter, Together AI, Cerebras, GitHub Models, Cloudflare, Cohere, Local Ollama.
    """
    providers = []

    def get_keys(name: str, env_var: str) -> List[str]:
        raw = (keys_dict.get(name) if keys_dict else None) or os.environ.get(env_var, "")
        return _parse_keys(raw)

    # ── Tier 1: Top-Tier Priority Models (Ox Alpha & Gemini 2.0 Flash) ────
    openrouter_keys = get_keys("openrouter", "OPENROUTER_API_KEY")
    gemini_keys     = get_keys("gemini", "GEMINI_API_KEY")

    if openrouter_keys:
        providers.append(("OpenRouter", _call_openrouter, openrouter_keys))
    if gemini_keys:
        providers.append(("Gemini", _call_gemini, gemini_keys))

    # ── Tier 2: Fallback Backup Pool ──────────────────────────────────────
    groq_keys       = get_keys("groq", "GROQ_API_KEY")
    together_keys   = get_keys("together", "TOGETHER_API_KEY")
    cerebras_keys   = get_keys("cerebras", "CEREBRAS_API_KEY")
    github_keys     = get_keys("github", "GITHUB_API_KEY")
    cloudflare_keys = get_keys("cloudflare", "CLOUDFLARE_API_KEY")
    cohere_keys     = get_keys("cohere", "COHERE_API_KEY")

    if groq_keys:
        providers.append(("Groq", _call_groq, groq_keys))
    if together_keys:
        providers.append(("Together AI", _call_together, together_keys))
    if cerebras_keys:
        providers.append(("Cerebras", _call_cerebras, cerebras_keys))
    if github_keys:
        providers.append(("GitHub Models", _call_github, github_keys))
    if cloudflare_keys:
        providers.append(("Cloudflare AI", _call_cloudflare, cloudflare_keys))
    if cohere_keys:
        providers.append(("Cohere", _call_cohere, cohere_keys))

    enable_ollama = enable_ollama_fallback or (os.environ.get("ENABLE_OLLAMA_FALLBACK", "False").lower() in ("true", "1", "yes"))
    if enable_ollama:
        providers.append(("Local Ollama", lambda sys_p, usr_p, _: _call_ollama(sys_p, usr_p), ["dummy"]))

    if not providers:
        print("[AIDirector] ⚠️ No API keys or Ollama fallback configured.")
        return None

    if not auto_fallback:
        providers = providers[:1]

    for name, func, keys in providers:
        try:
            print(f"[AIDirector] Attempting LLM request via {name}...")
            text = func(system_prompt, user_prompt, keys)
            if text and text.strip():
                print(f"[AIDirector] ✅ Success via provider: {name}")
                return text
        except Exception as exc:
            print(f"[AIDirector] ⚠️ Primary top-tier model hit rate limit, promoting next elite model in queue... ({name} failed: {exc})")
            continue

    print("[AIDirector] ❌ All configured AI providers/keys failed — falling back to math pipeline.")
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
    enable_ollama_fallback: bool = False,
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
            '    "visual_keyword": "<single English search keyword for background B-roll matching emotional tone e.g. nature, rain, fire, meditation, mountain, gaming, urban, space>",\n'
            '    "titles": [\n'
            '      "<10-15 word Hindi title ending with #shorts #viral #trending #hindi>",\n'
            '      "<title 2>",\n'
            '      "<title 3>"\n'
            "    ],\n"
            '    "tags": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>", "<keyword5>"]\n'
            "  }\n"
            "]"
        )

        raw = get_ai_response(
            system_prompt,
            user_prompt,
            keys_dict=keys_dict,
            auto_fallback=auto_fallback,
            enable_ollama_fallback=enable_ollama_fallback,
        )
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
        vk     = str(item.get("visual_keyword", "relaxing nature")).strip().lower()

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
            "visual_keyword": vk if vk else "relaxing nature",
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

