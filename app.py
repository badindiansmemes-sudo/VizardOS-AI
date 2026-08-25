"""
app.py — Auto-Clipper Pro Max | Built by Vansh Goyal  (v6)

New in v6:
  • AI DIRECTOR (Groq / Llama 3.3) — the pipeline now understands the video
    instead of just measuring word-density. When GROQ_API_KEY is set, the
    AI reads the whole transcript, picks the moments that work as a
    standalone hook → build-up → payoff story, and writes real Hindi
    clickbait titles + SEO tags + a "why this hooks viewers" line for each
    clip in one pass (ai_director.py). Falls back to the old math pipeline
    (clipper.py + template titles in analytics.py) automatically if the
    key/package is missing or the API call fails — nothing breaks offline.
  • AUTO JUMP-CUTS (jump_cutter.py) — silence gaps and filler words
    ("matlab", "umm", "actually" …) are detected from the existing
    word-level timestamps and trimmed out before the crop/subtitle steps,
    with subtitle timing automatically remapped onto the tightened clip.

Previous changes (v5):
  • VANSH GOYAL SPECIAL EDITION BRANDING
  • DUPLICATE VIDEO GUARD — processed_history.json tracks every processed
    video.  Pipeline aborts with a Hinglish warning before wasting bandwidth
    on a URL that has already been clipped.
  • 5 CLIPS PER RUN — NUM_CLIPS raised from 3 to 5 for more content output.
  • AUTO-TRANSITIONS + QUALITY BOOST — every clip gets a 0.2 s fade-in,
    0.2 s fade-out, unsharp HDR sharpening, and saturation/contrast lift
    baked into the final polish pass (video_editor.apply_final_polish).

Previous changes (v4):
  • DUAL-MODE INPUT — "📌 Manual Link" and "🔍 Auto-Search" with yt-dlp's
    ytsearch1: protocol for keyword-based auto-download.
  • YOLO SPORTS TRACKER — YOLOv8n + ByteTrack sniper-lock dynamic 9:16 crop.

Pipeline:
  [Duplicate guard] → Download → Transcribe → Top-5 Clip Selection
    → Per-clip analytics → Build 5 clips → Record to history → Display

Run:
  python app.py
"""

import env_bootstrap  # noqa: F401 — MUST be the very first import. Redirects
                       # every model/cache download (Whisper, YOLO, NLTK,
                       # PyTorch) off the C: drive, and registers the pip
                       # nvidia-cublas/cudnn DLL folders for GPU transcription,
                       # before those libraries get a chance to load without it.
from dotenv import load_dotenv
load_dotenv()  # Load GROQ_API_KEY (and any other secrets) from .env

import os
import torch
import asyncio
import socket
import sys
import logging


class SuppressSocketSendError(logging.Filter):
    def filter(self, record):
        return "socket.send() raised exception" not in record.getMessage()


logging.getLogger().addFilter(SuppressSocketSendError())
logging.getLogger("uvicorn.error").addFilter(SuppressSocketSendError())
logging.getLogger("websockets.server").addFilter(SuppressSocketSendError())

if sys.platform == "win32":
    from asyncio.proactor_events import _ProactorBasePipeTransport

    def silent_call_connection_lost(self, exc):
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        self._sock.close()

    _ProactorBasePipeTransport._call_connection_lost = silent_call_connection_lost
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import tempfile
import time
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# Redirect ALL temporary files to the D: drive project folder.
# Must be set before any downstream module (video_editor, transcriber, etc.)
# calls tempfile.mkdtemp() so every temp write goes to D: not C:System.
# ---------------------------------------------------------------------------
_LOCAL_TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(_LOCAL_TEMP, exist_ok=True)
tempfile.tempdir = _LOCAL_TEMP

import gradio as gr

from downloader   import download_video, fetch_video_info, load_history, record_processed, find_fresh_search_target
from transcriber  import transcribe, transcribe_with_groq, transcribe_with_hf_space, unload_model
from clipper      import find_top_clips
from video_editor import build_all_clips
from analytics    import (
    clip_analytics,
    format_score_breakdown,
    extract_thumbnail_color,
)
from thumbnail_generator import generate_thumbnail
import ai_director
import youtube_uploader
import Youtubewright

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

NUM_CLIPS = 5

GROQ_CLOUD_MODEL = "Groq Cloud (Fast, Needs API Key)"
HF_SPACE_MODEL   = "HF Space Cloud (100% Free, Zero VRAM)"
LOCAL_MODEL_MAP = {
    "base (Local)":   "base",
    "small (Local)":  "small",
    "medium (Local)": "medium",
}

# "Auto" is intentionally gone — only these two are legal
LANG_OPTIONS = ["Hindi", "English (Translate)"]

VIBE_OPTIONS = [
    "🚀 General Viral",
    "🗿 Sigma / Motivational",
    "😂 Comedy / Roast",
    "🧠 Educational / Podcast",
]

PROFILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles.json")

DEFAULT_PROFILES = {
    "Default": {
        "vibe": "🚀 General Viral",
        "language": "Hindi",
        "subtitle_style": "MrBeast Dynamic",
    },
    "Sigma / Motivational": {
        "vibe": "🗿 Sigma / Motivational",
        "language": "Hindi",
        "subtitle_style": "MrBeast Dynamic",
    },
    "Comedy / Roast": {
        "vibe": "😂 Comedy / Roast",
        "language": "Hindi",
        "subtitle_style": "MrBeast Dynamic",
    },
    "Educational / Podcast": {
        "vibe": "🧠 Educational / Podcast",
        "language": "English (Translate)",
        "subtitle_style": "Classic Static",
    },
}


def load_profiles() -> dict:
    if not os.path.exists(PROFILES_PATH):
        try:
            with open(PROFILES_PATH, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_PROFILES, f, indent=2)
        except Exception:
            pass
        return DEFAULT_PROFILES
    try:
        with open(PROFILES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else DEFAULT_PROFILES
    except Exception:
        return DEFAULT_PROFILES


def get_profile_names() -> list[str]:
    profiles = load_profiles()
    return list(profiles.keys())


def load_profile_settings(profile_name: str) -> tuple[str, str, str]:
    profiles = load_profiles()
    p = profiles.get(profile_name, DEFAULT_PROFILES.get("Default", {}))
    vibe = p.get("vibe", "🚀 General Viral")
    lang = p.get("language", "Hindi")
    sub  = p.get("subtitle_style", "MrBeast Dynamic")
    return vibe, lang, sub


def _persist_api_keys(keys_dict: dict) -> None:
    """Set API keys in process env and upsert them into the root .env file."""
    env_map = {
        "groq":       "GROQ_API_KEY",
        "gemini":     "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "together":   "TOGETHER_API_KEY",
        "cerebras":   "CEREBRAS_API_KEY",
        "github":     "GITHUB_API_KEY",
        "cloudflare": "CLOUDFLARE_API_KEY",
        "cohere":     "COHERE_API_KEY",
        "pexels":     "PEXELS_API_KEY",
    }

    lines: list[str] = []
    if os.path.isfile(_ENV_PATH):
        with open(_ENV_PATH, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

    for key_name, env_var in env_map.items():
        val = (keys_dict.get(key_name) or "").strip()
        if not val:
            continue
        os.environ[env_var] = val
        key_line = f"{env_var}={val}"
        updated = False
        for i, line in enumerate(lines):
            if line.strip().startswith(f"{env_var}="):
                lines[i] = key_line
                updated = True
                break
        if not updated:
            lines.append(key_line)

    with open(_ENV_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("[App] ✅ API keys saved to .env")


def save_all_keys(
    groq: str,
    gemini: str,
    openrouter: str,
    together: str,
    cerebras: str,
    github: str,
    cloudflare: str,
    cohere: str,
    pexels: str,
) -> str:
    """
    Bulletproof API Key Saver:
    1. Permanently updates/appends keys into root .env file.
    2. Instantly updates active os.environ memory for immediate detection without restarting.
    3. Displays popup info notification and status markdown.
    """
    keys_dict = {
        "groq": groq,
        "gemini": gemini,
        "openrouter": openrouter,
        "together": together,
        "cerebras": cerebras,
        "github": github,
        "cloudflare": cloudflare,
        "cohere": cohere,
        "pexels": pexels,
    }
    _persist_api_keys(keys_dict)
    msg = "✅ **API Keys successfully saved to `.env` and applied to active memory!**"
    try:
        gr.Info("✅ API Keys successfully saved and applied!")
    except Exception:
        pass
    return msg

# ---------------------------------------------------------------------------
# _emit helper
# ---------------------------------------------------------------------------
# Outputs wired to run_btn.click (27 total):
#   [0]      status_box
#   [1-5]    video_out_1 … video_out_5
#   [6-10]   thumb_out_1 … thumb_out_5
#   [11-15]  score_out_1 … score_out_5
#   [16-20]  tags_out_1  … tags_out_5
#   [21-25]  titles_out_1 … titles_out_5
#   [26]     color_out
# ---------------------------------------------------------------------------

_BLANK_VIDEOS  = (None, None, None, None, None)
_BLANK_THUMBS  = (None, None, None, None, None)
_BLANK_STRINGS = ("", "", "", "", "")

_PAD_V = [None] * NUM_CLIPS
_PAD_S = [""]   * NUM_CLIPS


def _emit(
    status: str,
    videos:  tuple = _BLANK_VIDEOS,
    thumbs:  tuple = _BLANK_THUMBS,
    scores:  tuple = _BLANK_STRINGS,
    tags:    tuple = _BLANK_STRINGS,
    titles:  tuple = _BLANK_STRINGS,
    color:   str   = "",
) -> tuple:
    """
    Pack all 27 outputs into a single tuple every yield must return.

    Layout:
      [0]      status_box
      [1-5]    video_out_1 … video_out_5
      [6-10]   thumb_out_1 … thumb_out_5
      [11-15]  score_out_1 … score_out_5
      [16-20]  tags_out_1  … tags_out_5
      [21-25]  titles_out_1 … titles_out_5
      [26]     color_out
    """
    v  = (list(videos) + _PAD_V)[:NUM_CLIPS]
    th = (list(thumbs) + _PAD_V)[:NUM_CLIPS]
    s  = (list(scores) + _PAD_S)[:NUM_CLIPS]
    tg = (list(tags)   + _PAD_S)[:NUM_CLIPS]
    ti = (list(titles) + _PAD_S)[:NUM_CLIPS]
    return (status, *v, *th, *s, *tg, *ti, color)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    mode:                str,   # "📌 Manual Link" or "🔍 Auto-Search"
    url:                 str,
    keyword:             str,
    clip_duration:       int,
    model_size:          str,
    subtitle_lang:       str,
    vibe:                str,
    subtitle_style:      str,
    groq_api_key:        str,
    gemini_api_key:      str,
    openrouter_api_key:  str,
    together_api_key:    str,
    cerebras_api_key:    str,
    github_api_key:      str,
    cloudflare_api_key:  str,
    cohere_api_key:      str,
    pexels_api_key:      str,
    enable_auto_fallback: bool,
    enable_face_crop:    bool,
    enable_subtitles:    bool,
    enable_emoji:        bool,
    enable_sfx:          bool,
    enable_progress_bar: bool,
    enable_jump_cuts:    bool,
    enable_ai_director:  bool,
    enable_ollama_fallback: bool = False,
    enable_split_screen: bool = False,
    enable_camouflage:   bool = False,
    enable_ai_hook:      bool = False,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
):
    """
    Full pipeline — streams 27-tuple updates to the Gradio UI.
    """
    # ── Persist / hot-swap API keys from the UI ─────────────────────────────
    keys_dict = {
        "groq":       groq_api_key,
        "gemini":     gemini_api_key,
        "openrouter": openrouter_api_key,
        "together":   together_api_key,
        "cerebras":   cerebras_api_key,
        "github":     github_api_key,
        "cloudflare": cloudflare_api_key,
        "cohere":     cohere_api_key,
        "pexels":     pexels_api_key,
    }
    _persist_api_keys(keys_dict)

    # ── Resolve the input source depending on mode & URL format ──────────────
    def _is_direct_video_url_or_id(s: str) -> bool:
        clean = s.strip()
        if "youtube.com" in clean or "youtu.be" in clean or clean.startswith("http://") or clean.startswith("https://"):
            return True
        if len(clean) == 11 and re.match(r"^[A-Za-z0-9_-]{11}$", clean):
            return True
        return False

    raw_input = (keyword if mode == "🔍 Auto-Search" else url).strip()
    is_search = (mode == "🔍 Auto-Search") or not _is_direct_video_url_or_id(raw_input)

    if is_search:
        query = raw_input
        if not query:
            yield _emit("❌ Please enter a search keyword.")
            return
        source = None
    else:
        source = raw_input
        if not source:
            yield _emit("❌ Please enter a valid YouTube URL.")
            return

    try:
        # ── 0. Duplicate guard (only checks real video IDs) ─────────────────
        progress(0.02, desc="Checking duplicate guard …")

        if is_search:
            yield _emit(
                f"🔍 Searching YouTube for \"{query}\" — scanning top 30 results "
                "and skipping already-processed videos …"
            )
            try:
                source, video_id, _peek_title = find_fresh_search_target(query)
                yield _emit(
                    f"✅ Fresh video found: \"{_peek_title}\"\n"
                    f"   ID: {video_id}  |  URL: {source}"
                )
            except RuntimeError as exc:
                if "ALL_PROCESSED" in str(exc):
                    yield _emit(
                        "⚠️  Vansh Bhai, is keyword ki top 30 videos aap already "
                        "use kar chuke ho! Naya keyword dalo. 🙏"
                    )
                else:
                    yield _emit(f"❌ Search failed: {exc}")
                return
        else:
            yield _emit("🔍 Resolving video ID — checking duplicate history …")
            video_id, _peek_title = fetch_video_info(source)
            history = load_history()

            if video_id in history and video_id not in ("search_target", "direct_input", "unknown") and len(video_id) <= 20:
                entry = history[video_id]
                yield _emit(
                    "⚠️  Vansh Bhai, yeh video aap pehle hi process kar chuke ho!\n\n"
                    f"   Title        : {entry.get('title', _peek_title)}\n"
                    f"   Processed on : {entry.get('processed_at', 'unknown')}\n\n"
                    "   Duplicate upload se bachne ke liye pipeline stopped.\n"
                    "   Koi aur video try karo! 🙏"
                )
                return

            yield _emit(f"✅ No duplicate found for: \"{_peek_title}\"  (id={video_id})")

        # ── 1. Download ─────────────────────────────────────────────────────
        progress(0.05, desc="Downloading video …")
        yield _emit("⏳ Downloading video …")

        t0                    = time.time()
        video_path, vid_title = download_video(source)
        elapsed               = round(time.time() - t0, 1)
        yield _emit(
            f"✅ Downloaded in {elapsed}s\n"
            f"   Title : {vid_title}\n"
            f"   File  : {os.path.basename(video_path)}"
        )

        # ── 2. Transcribe (Groq / HF Space / local faster-whisper) ─────────
        progress(0.15, desc="Transcribing audio …")
        use_groq  = (model_size == GROQ_CLOUD_MODEL)
        use_hf    = (model_size == HF_SPACE_MODEL)

        if use_groq:
            yield _emit(
                f"⏳ Transcribing via Groq Cloud (whisper-large-v3)  "
                f"[output lang: {subtitle_lang}] …"
            )
        elif use_hf:
            yield _emit(
                f"⏳ Transcribing via HF Space Cloud (free Whisper, zero VRAM)  "
                f"[output lang: {subtitle_lang}] …"
            )
        else:
            yield _emit(
                f"⏳ Transcribing locally with '{model_size}'  "
                f"[output lang: {subtitle_lang}]  ·  Urdu auto-detection DISABLED …"
            )

        t0 = time.time()
        if use_groq:
            transcript = transcribe_with_groq(
                video_path,
                subtitle_lang = subtitle_lang,
            )
        elif use_hf:
            transcript = transcribe_with_hf_space(
                video_path,
                subtitle_lang = subtitle_lang,
            )
        else:
            local_model = LOCAL_MODEL_MAP.get(
                model_size,
                model_size.replace(" (Local)", ""),
            )
            transcript = transcribe(
                video_path,
                model_size    = local_model,
                subtitle_lang = subtitle_lang,
            )
            # Release GPU memory — everything downstream is CPU-only
            unload_model()

        elapsed    = round(time.time() - t0, 1)
        word_count = len(transcript["full_text"].split())
        reported   = transcript["language"]
        if use_groq:
            backend = "Groq whisper-large-v3"
        elif use_hf:
            backend = "HF Whisper Space"
        else:
            backend = "faster-whisper"
        yield _emit(
            f"✅ Transcribed in {elapsed}s — {word_count} words  "
            f"({backend} reported lang='{reported}')"
        )

        # ── 3. Top-N clip selection — AI Director first, math fallback ───────
        progress(0.30, desc="Finding the best moments …")

        ai_clips = None
        if enable_ai_director:
            yield _emit(
                f"🤖 Asking AI Director (Multi-API Fallback) for \"{vibe}\" moments …"
            )
            ai_clips = ai_director.ai_select_and_refine_clips(
                transcript,
                clip_duration=clip_duration,
                top_n=NUM_CLIPS,
                vibe=vibe,
                keys_dict=keys_dict,
                auto_fallback=enable_auto_fallback,
            )

        if ai_clips:
            top_clips = [(c["start"], c["end"], c["virality_score"] / 100.0) for c in ai_clips]
            ai_meta_by_index = {i: c for i, c in enumerate(ai_clips)}
            summary = "  |  ".join(
                f"#{i+1} {c['start']:.1f}→{c['end']:.1f}s (AI score={c['virality_score']})"
                for i, c in enumerate(ai_clips)
            )
            yield _emit(f"✅ AI Director picked {len(ai_clips)} clips:  {summary}")
        else:
            ai_meta_by_index = {}
            if enable_ai_director:
                yield _emit("⚠️  AI Director unavailable/failed — using math-only scoring instead …")
            yield _emit("⏳ Sliding-window score: dialogue density + hook words …")
            top_clips = find_top_clips(
                transcript,
                clip_duration = clip_duration,
                top_n         = NUM_CLIPS,
            )
            summary = "  |  ".join(
                f"#{i+1} {s:.1f}→{e:.1f}s (score={sc:.2f})"
                for i, (s, e, sc) in enumerate(top_clips)
            )
            yield _emit(f"✅ Top {len(top_clips)} clips:  {summary}")

        # ── 4. Per-clip analytics ───────────────────────────────────────────
        progress(0.42, desc="Running per-clip analytics …")
        yield _emit(
            "📊 Evaluating clip hook scores, emotional valence, and titles …"
        )

        per_clip: list[dict] = []
        for i, (clip_start, clip_end, _) in enumerate(top_clips):
            # Math breakdown (WPM/density/hooks/clarity) always computed —
            # it's what the numeric "Viral Score Breakdown" box shows.
            ca = clip_analytics(transcript, clip_start, clip_end)

            ai_meta = ai_meta_by_index.get(i)
            if ai_meta and ai_meta.get("titles"):
                # AI Director already wrote titles/tags/reasoning for this clip.
                ca["tags"]     = ai_meta["tags"] or ca["tags"]
                ca["titles"]   = ai_meta["titles"]
                ca["visual_keyword"] = ai_meta.get("visual_keyword", "relaxing nature")
                ca["tags_display"]   = (
                    "  ".join(f"#{t.replace(' ', '')}" for t in ca["tags"])
                    if ca["tags"] else ca["tags_display"]
                )
                ca["titles_display"] = "\n".join(f"{j+1}.  {t}" for j, t in enumerate(ca["titles"]))
                if ai_meta.get("reasoning"):
                    ca["titles_display"] += f"\n\n🤖 {ai_meta['reasoning']}"
            elif enable_ai_director and not ai_clips:
                # AI Director failed at the selection stage — still try a
                # lighter per-clip AI title pass on the math-chosen window.
                ai_titles = ai_director.ai_titles_tags_for_clip(
                    ca["clip_text"],
                    keys_dict=keys_dict,
                    auto_fallback=enable_auto_fallback,
                )
                if ai_titles:
                    ca["titles"] = ai_titles["titles"]
                    ca["visual_keyword"] = ai_titles.get("visual_keyword", "relaxing nature")
                    if ai_titles.get("tags"):
                        ca["tags"] = ai_titles["tags"]
                        ca["tags_display"] = "  ".join(f"#{t.replace(' ', '')}" for t in ca["tags"])
                    ca["titles_display"] = "\n".join(f"{j+1}.  {t}" for j, t in enumerate(ca["titles"]))

            if "visual_keyword" not in ca:
                ca["visual_keyword"] = "relaxing nature"

            per_clip.append(ca)
            print(
                f"[Analytics] Clip #{i+1}: score={ca['score']}/100  "
                f"visual_keyword='{ca['visual_keyword']}'  "
                f"tags={ca['tags']}  "
                f"words={len(ca['clip_text'].split())}"
            )

        from analytics import _ZERO_BREAKDOWN
        while len(per_clip) < NUM_CLIPS:
            per_clip.append({
                "score":          0,
                "label":          "— Not enough content —",
                "breakdown":      dict(_ZERO_BREAKDOWN),
                "tags":           [],
                "tags_display":   "(clip not available)",
                "titles":         [],
                "titles_display": "(clip not available)",
                "visual_keyword": "relaxing nature",
                "clip_text":      "",
            })
        while len(top_clips) < NUM_CLIPS:
            top_clips.append((0.0, 0.0, 0.0))

        score_strs = tuple(
            format_score_breakdown(
                per_clip[i], i + 1,
                top_clips[i][0], top_clips[i][1]
            )
            for i in range(NUM_CLIPS)
        )
        tags_strs   = tuple(per_clip[i]["tags_display"]   for i in range(NUM_CLIPS))
        titles_strs = tuple(per_clip[i]["titles_display"] for i in range(NUM_CLIPS))

        thumb_color = extract_thumbnail_color(
            video_path, at_second=top_clips[0][0] + 1.0
        )
        color_html  = _color_swatch(thumb_color)

        yield _emit(
            f"✅ Analytics done  —  Clip scores: "
            + " | ".join(f"#{i+1} {per_clip[i]['score']}/100" for i in range(min(len(per_clip), NUM_CLIPS))),
            scores = score_strs,
            tags   = tags_strs,
            titles = titles_strs,
            color  = color_html,
        )

        # ── 5. Build all clips (process-isolated) ───────────────────────────
        progress(0.55, desc="Building clips …")
        yield _emit(
            f"⏳ Building {len(top_clips)} clips "
            f"(subtitle style: {subtitle_style}) …",
            scores = score_strs,
            tags   = tags_strs,
            titles = titles_strs,
            color  = color_html,
        )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        t0 = time.time()

        # Pre-screen clips: any slot where start == end (zero-duration padding
        # inserted when the source is too short) is skipped outright — no
        # subprocess spawned, no YOLO/FFmpeg initialised.
        valid_clips:   list = []
        skipped_slots: set  = set()
        for i, (s, e, sc) in enumerate(top_clips):
            if e <= s:
                print(f"[App] Skipping Clip {i+1} — source video too short "
                      f"(start={s:.1f}s == end={e:.1f}s).")
                skipped_slots.add(i)
            else:
                valid_clips.append((s, e, sc))

        v_keywords = [c.get("visual_keyword", "relaxing nature") for c in per_clip]

        built_paths = build_all_clips(
            source_video        = video_path,
            clips               = valid_clips,
            transcript          = transcript,
            enable_face_crop    = enable_face_crop,
            enable_subtitles    = enable_subtitles,
            enable_sfx          = enable_sfx,
            enable_progress_bar = enable_progress_bar,
            enable_jump_cuts    = enable_jump_cuts,
            use_emoji           = enable_emoji,
            subtitle_style      = subtitle_style,
            enable_split_screen = enable_split_screen,
            enable_camouflage   = enable_camouflage,
            enable_ai_hook      = enable_ai_hook,
            visual_keywords     = v_keywords,
            pexels_api_key      = pexels_api_key,
            timestamp           = ts,
        )

        # Re-expand to NUM_CLIPS, re-inserting None for every skipped slot
        paths: list = []
        built_iter  = iter(built_paths)
        for i in range(NUM_CLIPS):
            if i in skipped_slots:
                paths.append(None)
            else:
                paths.append(next(built_iter, None))
        elapsed = round(time.time() - t0, 1)

        # Sanitise paths — reject None, missing files, and 0-byte stubs so
        # Gradio never receives an unplayable file into gr.Video.
        paths = [
            p if (p and os.path.isfile(p) and os.path.getsize(p) > 0) else None
            for p in paths
        ]
        while len(paths) < NUM_CLIPS:
            paths.append(None)

        ok = sum(1 for p in paths if p is not None)

        # ── 6. Auto-thumbnails ──────────────────────────────────────────────
        progress(0.92, desc="Generating auto-thumbnails …")
        yield _emit(
            f"⏳ Generating auto-thumbnails for {ok} clips …",
            videos = tuple(paths[:NUM_CLIPS]),
            scores = score_strs,
            tags   = tags_strs,
            titles = titles_strs,
            color  = color_html,
        )

        thumb_paths: list = []
        for i in range(NUM_CLIPS):
            clip_start, clip_end, _ = top_clips[i]
            if i in skipped_slots or clip_end <= clip_start:
                thumb_paths.append(None)
                continue
            titles_list = per_clip[i].get("titles") or []
            title_text  = titles_list[0] if titles_list else f"Clip {i+1}"
            thumb_out   = os.path.join(OUTPUT_DIR, f"thumb{i+1}_{ts}.jpg")
            thumb_path  = generate_thumbnail(
                video_path  = video_path,
                clip_start  = clip_start,
                clip_end    = clip_end,
                title_text  = title_text,
                out_path    = thumb_out,
                accent_hex  = thumb_color if thumb_color else "#FFD60A",
            )
            thumb_paths.append(thumb_path)

        while len(thumb_paths) < NUM_CLIPS:
            thumb_paths.append(None)

        if ok > 0:
            record_processed(video_id, vid_title)
            print(f"[App] Recorded to history: {video_id!r} → {vid_title!r}")

        thumbs_ok = sum(1 for p in thumb_paths if p is not None)
        progress(1.0, desc="Done!")
        yield _emit(
            f"✅ All done in {elapsed}s — {ok}/{NUM_CLIPS} clips rendered, "
            f"{thumbs_ok}/{NUM_CLIPS} thumbnails generated.\n"
            f"   📝 Saved to processed_history.json (won't be processed twice).",
            videos = tuple(paths[:NUM_CLIPS]),
            thumbs = tuple(thumb_paths[:NUM_CLIPS]),
            scores = score_strs,
            tags   = tags_strs,
            titles = titles_strs,
            color  = color_html,
        )

    except BaseException as exc:
        # Catches both normal Exception and OS-level BaseException subclasses
        # (WinError 1455, MemoryError) that would otherwise kill the Gradio
        # worker thread and take the server down.
        err_msg = (
            f"❌ Error: {exc}\n\n{traceback.format_exc()}"
            if not isinstance(exc, (MemoryError, OSError))
            else f"💥 Fatal OS error — server kept alive. Restart the run.\n\n{traceback.format_exc()}"
        )
        print(f"[App] Pipeline error: {exc}")
        try:
            yield _emit(err_msg)
        except Exception:
            pass   # generator may already be exhausted; nothing more to do


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _color_swatch(hex_color: str) -> str:
    """Render a coloured circle + hex code as an HTML snippet."""
    if not hex_color or not hex_color.startswith("#"):
        return ""
    return (
        f'<div style="display:flex;align-items:center;gap:10px;'
        f'padding:10px 14px;border-radius:10px;'
        f'background:#1a1a2e;border:1px solid #3f3f5a;width:fit-content;">'
        f'<div style="width:34px;height:34px;border-radius:50%;'
        f'background:{hex_color};border:2px solid #6366f1;flex-shrink:0;"></div>'
        f'<span style="font-family:monospace;font-size:1.05rem;'
        f'color:#e2e8f0;letter-spacing:0.06em;">{hex_color}</span>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Gradio layout
# ---------------------------------------------------------------------------

CSS = """
footer { display: none !important; }

/* ── Brand header ── */
#brand-header {
    text-align: center;
    padding: 18px 0 8px;
    border-bottom: 1px solid #2e2e4a;
    margin-bottom: 12px;
}
#brand-header h1 {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #a78bfa 0%, #6366f1 50%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Settings panel ── */
.settings-panel {
    background: #0f0f1e;
    border: 1px solid #3f3f5a;
    border-radius: 14px;
    padding: 16px;
}

/* ── Guide tab ── */
.guide-tab .prose { max-width: 900px; line-height: 1.75; }
.guide-tab h2 { color: #c4b5fd; margin-top: 1.5em; }
.guide-tab h3 { color: #a5b4fc; margin-top: 1.2em; }
.guide-tab li { margin-bottom: 0.4em; }

/* ── Status log ── */
#status-box textarea {
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 0.80rem;
    line-height: 1.65;
}

/* ── Analytics textboxes — monospace, support Devanagari via system fonts ── */
.analytics-box textarea {
    font-family: 'Noto Sans Devanagari', 'Mangal', 'JetBrains Mono',
                 'Fira Code', monospace;
    font-size: 0.90rem;
    line-height: 1.65;
}

/* ── Horizontal clip rows ── */
.clip-row {
    border: 1px solid #3f3f5a;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 18px;
    background: #0f0f1e;
    align-items: flex-start !important;
}

.clip-video-col {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
}

.clip-analytics-col {
    padding-left: 12px;
    border-left: 2px solid #2e2e4a;
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.section-header {
    border-top: 1px solid #2e2e4a;
    padding-top: 10px;
    margin-top: 6px;
}

.toggle-row label { font-size: 0.88rem; }

#mode-radio {
    background: #0f0f1e;
    border: 1px solid #3f3f5a;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 4px;
}
#mode-radio .wrap { gap: 24px; }
#mode-radio label { font-size: 0.95rem; font-weight: 600; }

.rank-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 99px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
"""


THEME = gr.themes.Soft(
    primary_hue   = gr.themes.colors.violet,
    secondary_hue = gr.themes.colors.indigo,
    neutral_hue   = gr.themes.colors.slate,
    font          = [gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
)


with gr.Blocks(title="VizardOS AI") as demo:

    # ── Brand header (above tabs) ────────────────────────────────────────────
    gr.Markdown(
        "# ✂️ VizardOS AI - The Ultimate Open-Source Shorts Generator",
        elem_id="brand-header",
    )

    with gr.Tab("🎬 VizardOS Studio"):

        with gr.Row():
            # ── Left: video input + generate (prominent) ───────────────────────
            with gr.Column(scale=2):

                mode_radio = gr.Radio(
                    choices = ["📌 Manual Link", "🔍 Auto-Search"],
                    value   = "📌 Manual Link",
                    label   = "Input Mode",
                    info    = (
                        "Manual Link — paste a direct YouTube / Reels URL.  "
                        "Auto-Search — type a topic and let yt-dlp find the top YouTube result."
                    ),
                    elem_id = "mode-radio",
                )

                url_input = gr.Textbox(
                    label       = "YouTube / Instagram Reels URL",
                    placeholder = "https://www.youtube.com/watch?v=...",
                    lines       = 2,
                    visible     = True,
                )
                keyword_input = gr.Textbox(
                    label       = "Search Keyword",
                    placeholder = "Enter topic e.g., viral kids cartoon or stock market facts",
                    lines       = 2,
                    visible     = False,
                    info        = "yt-dlp will search YouTube and auto-download the #1 result.",
                )

                clip_dur_slider = gr.Slider(
                    minimum = 30, maximum = 60, value = 45, step = 5,
                    label   = "Clip Length (seconds)",
                )

                run_btn = gr.Button(
                    "🚀  Generate Top 5 Clips",
                    variant = "primary",
                    size    = "lg",
                )

                status_box = gr.Textbox(
                    label="Pipeline Status",
                    interactive=False,
                    lines=4,
                    elem_id="status-box",
                )

            # ── Right: settings stacked neatly ─────────────────────────────────
            with gr.Column(scale=1, elem_classes=["settings-panel"]):

                gr.Markdown("### ⚙️ Quick Settings")
                gr.Markdown("💡 *Tip: Add & rotate multiple API keys in the **🗝️ API Key Vault** tab!*")

                profile_dropdown = gr.Dropdown(
                    choices = get_profile_names(),
                    value   = "Default",
                    label   = "📁 Channel Preset Profile",
                    info    = "Load pre-saved channel UI presets.",
                )

                model_radio = gr.Radio(
                    choices = [
                        GROQ_CLOUD_MODEL,
                        HF_SPACE_MODEL,
                        "base (Local)",
                        "small (Local)",
                        "medium (Local)",
                    ],
                    value   = GROQ_CLOUD_MODEL,
                    label   = "Transcription Model",
                    info    = "Groq Cloud = zero VRAM · HF Space = free · Local = offline",
                )

                vibe_dropdown = gr.Dropdown(
                    choices = VIBE_OPTIONS,
                    value   = "🚀 General Viral",
                    label   = "Content Vibe",
                    info    = "AI Director prioritises moments that match this tone.",
                )

                subtitle_style = gr.Radio(
                    choices = ["Classic Static", "MrBeast Dynamic"],
                    value   = "MrBeast Dynamic",
                    label   = "Subtitle Style",
                )

                lang_dropdown = gr.Dropdown(
                    choices = LANG_OPTIONS,
                    value   = "Hindi",
                    label   = "Subtitle / Transcript Language",
                    info    = (
                        "Hindi → Devanagari output  |  "
                        "English (Translate) → Hindi audio to English text"
                    ),
                )

        gr.Markdown("### ⚙️ Feature Toggles", elem_classes=["section-header"])
        with gr.Row(elem_classes=["toggle-row"]):
            face_crop_cb    = gr.Checkbox(value=True,  label="🏃 YOLOv8 Sports Tracking (Dynamic 9:16)")
            subtitles_cb    = gr.Checkbox(value=True,  label="💬 Burn Subtitles")
            emoji_cb        = gr.Checkbox(value=True,  label="😄 Emoji Injection")
            sfx_cb          = gr.Checkbox(value=True,  label="🔊 Local SFX Overlay")
            progress_bar_cb = gr.Checkbox(value=True,  label="📊 TikTok Progress Bar")
        with gr.Row(elem_classes=["toggle-row"]):
            jumpcut_cb      = gr.Checkbox(value=True,  label="✂️ Auto Jump-Cuts (trim silence & filler words)")
            ai_director_cb  = gr.Checkbox(
                value=True,
                label="🤖 AI Director (Groq — story-aware clip picks + AI titles)",
                info="Needs GROQ_API_KEY (UI field or .env). Falls back to math-only if unavailable.",
            )
            chk_ollama_fallback = gr.Checkbox(
                value=False,
                label="🦙 Enable Local Ollama Fallback (http://localhost:11434)",
                info="Seamlessly route prompts to local Ollama if cloud API keys fail.",
            )

        with gr.Accordion("🛡️ Anti-Copyright & Monetization Safe Mode", open=False):
            chk_split_screen = gr.Checkbox(
                value=False,
                label="Enable Split-Screen (Adds satisfying/nature video at the bottom)",
            )
            chk_camouflage = gr.Checkbox(
                value=False,
                label="Enable Audio/Color Camouflage (1.05x speed, color shift, 10% BGM)",
            )
            chk_ai_hook = gr.Checkbox(
                value=False,
                label="Add Transformative Hook (Adds a 2-second context text/intro at the start)",
            )

        # Toggle URL ↔ Keyword input when the mode radio changes
        def _on_mode_change(mode: str):
            is_search = (mode == "🔍 Auto-Search")
            return (
                gr.update(visible=not is_search),
                gr.update(visible=is_search),
            )

        mode_radio.change(
            fn      = _on_mode_change,
            inputs  = [mode_radio],
            outputs = [url_input, keyword_input],
        )

        def _on_profile_change(p_name: str):
            vibe, lang, sub = load_profile_settings(p_name)
            return vibe, lang, sub

        profile_dropdown.change(
            fn      = _on_profile_change,
            inputs  = [profile_dropdown],
            outputs = [vibe_dropdown, lang_dropdown, subtitle_style],
        )

        # ── Generated clips & analytics (full width below the input row) ───────
        gr.Markdown("### 📽️ Generated Clips & Per-Clip Analytics",
                    elem_classes=["section-header"])

        with gr.Row(elem_classes=["clip-row"]):
            with gr.Column(scale=1, elem_classes=["clip-video-col"]):
                gr.HTML(
                    '<div class="rank-badge" style="background:#6366f1;color:#fff;">'
                    '🥇 CLIP #1 — BEST SCORE</div>'
                )
                video_out_1 = gr.Video(label="", interactive=False)
                thumb_out_1 = gr.Image(label="Auto Thumbnail", interactive=False)
            with gr.Column(scale=2, elem_classes=["clip-analytics-col"]):
                score_out_1 = gr.Textbox(
                    label        = "📈 Viral Score Breakdown",
                    interactive  = False,
                    lines        = 8,
                    elem_classes = ["analytics-box"],
                )
                tags_out_1 = gr.Textbox(
                    label        = "🏷️ SEO Keywords",
                    interactive  = False,
                    lines        = 2,
                    elem_classes = ["analytics-box"],
                )
                titles_out_1 = gr.Textbox(
                    label        = "🎯 Clickbait Titles (Hindi)",
                    interactive  = False,
                    lines        = 5,
                    elem_classes = ["analytics-box"],
                )

        with gr.Row(elem_classes=["clip-row"]):
            with gr.Column(scale=1, elem_classes=["clip-video-col"]):
                gr.HTML(
                    '<div class="rank-badge" style="background:#8b5cf6;color:#fff;">'
                    '🥈 CLIP #2</div>'
                )
                video_out_2 = gr.Video(label="", interactive=False)
                thumb_out_2 = gr.Image(label="Auto Thumbnail", interactive=False)
            with gr.Column(scale=2, elem_classes=["clip-analytics-col"]):
                score_out_2 = gr.Textbox(
                    label        = "📈 Viral Score Breakdown",
                    interactive  = False,
                    lines        = 8,
                    elem_classes = ["analytics-box"],
                )
                tags_out_2 = gr.Textbox(
                    label        = "🏷️ SEO Keywords",
                    interactive  = False,
                    lines        = 2,
                    elem_classes = ["analytics-box"],
                )
                titles_out_2 = gr.Textbox(
                    label        = "🎯 Clickbait Titles (Hindi)",
                    interactive  = False,
                    lines        = 5,
                    elem_classes = ["analytics-box"],
                )

        with gr.Row(elem_classes=["clip-row"]):
            with gr.Column(scale=1, elem_classes=["clip-video-col"]):
                gr.HTML(
                    '<div class="rank-badge" style="background:#a78bfa;color:#fff;">'
                    '🥉 CLIP #3</div>'
                )
                video_out_3 = gr.Video(label="", interactive=False)
                thumb_out_3 = gr.Image(label="Auto Thumbnail", interactive=False)
            with gr.Column(scale=2, elem_classes=["clip-analytics-col"]):
                score_out_3 = gr.Textbox(
                    label        = "📈 Viral Score Breakdown",
                    interactive  = False,
                    lines        = 8,
                    elem_classes = ["analytics-box"],
                )
                tags_out_3 = gr.Textbox(
                    label        = "🏷️ SEO Keywords",
                    interactive  = False,
                    lines        = 2,
                    elem_classes = ["analytics-box"],
                )
                titles_out_3 = gr.Textbox(
                    label        = "🎯 Clickbait Titles (Hindi)",
                    interactive  = False,
                    lines        = 5,
                    elem_classes = ["analytics-box"],
                )

        with gr.Row(elem_classes=["clip-row"]):
            with gr.Column(scale=1, elem_classes=["clip-video-col"]):
                gr.HTML(
                    '<div class="rank-badge" style="background:#7c3aed;color:#fff;">'
                    '🎯 CLIP #4</div>'
                )
                video_out_4 = gr.Video(label="", interactive=False)
                thumb_out_4 = gr.Image(label="Auto Thumbnail", interactive=False)
            with gr.Column(scale=2, elem_classes=["clip-analytics-col"]):
                score_out_4 = gr.Textbox(
                    label        = "📈 Viral Score Breakdown",
                    interactive  = False,
                    lines        = 8,
                    elem_classes = ["analytics-box"],
                )
                tags_out_4 = gr.Textbox(
                    label        = "🏷️ SEO Keywords",
                    interactive  = False,
                    lines        = 2,
                    elem_classes = ["analytics-box"],
                )
                titles_out_4 = gr.Textbox(
                    label        = "🎯 Clickbait Titles (Hindi)",
                    interactive  = False,
                    lines        = 5,
                    elem_classes = ["analytics-box"],
                )

        with gr.Row(elem_classes=["clip-row"]):
            with gr.Column(scale=1, elem_classes=["clip-video-col"]):
                gr.HTML(
                    '<div class="rank-badge" style="background:#6d28d9;color:#fff;">'
                    '🏅 CLIP #5</div>'
                )
                video_out_5 = gr.Video(label="", interactive=False)
                thumb_out_5 = gr.Image(label="Auto Thumbnail", interactive=False)
            with gr.Column(scale=2, elem_classes=["clip-analytics-col"]):
                score_out_5 = gr.Textbox(
                    label        = "📈 Viral Score Breakdown",
                    interactive  = False,
                    lines        = 8,
                    elem_classes = ["analytics-box"],
                )
                tags_out_5 = gr.Textbox(
                    label        = "🏷️ SEO Keywords",
                    interactive  = False,
                    lines        = 2,
                    elem_classes = ["analytics-box"],
                )
                titles_out_5 = gr.Textbox(
                    label        = "🎯 Clickbait Titles (Hindi)",
                    interactive  = False,
                    lines        = 5,
                    elem_classes = ["analytics-box"],
                )

        gr.Markdown("### 🎨 Dominant Thumbnail Colour  (from Clip #1 frame)",
                    elem_classes=["section-header"])
        color_out = gr.HTML()

    with gr.Tab("🗝️ API Key Vault (Multi-Account Support)"):
        gr.Markdown(
            """## 🗝️ Multi-Provider API Key Vault (Auto Key Rotation)

Paste **multiple API keys** per provider separated by commas or newlines (e.g. `key1, key2, key3`).  
VizardOS AI will automatically rotate through keys when rate limits (429/403) occur on key1!
"""
        )
        with gr.Row():
            groq_key_box = gr.TextArea(
                label="Groq API Keys (Comma-separated)",
                value=os.environ.get("GROQ_API_KEY", ""),
                placeholder="gsk_key1, gsk_key2, gsk_key3...",
                lines=3,
                info="Paste multiple Groq keys for automatic rate-limit rotation.",
            )
            gemini_key_box = gr.TextArea(
                label="Google AI Studio (Gemini) API Keys",
                value=os.environ.get("GEMINI_API_KEY", ""),
                placeholder="AIzaSy1..., AIzaSy2...",
                lines=3,
                info="Paste multiple Google Gemini keys.",
            )
        with gr.Row():
            openrouter_key_box = gr.TextArea(
                label="OpenRouter API Keys",
                value=os.environ.get("OPENROUTER_API_KEY", ""),
                placeholder="sk-or-v1-key1, sk-or-v1-key2...",
                lines=3,
                info="Paste multiple OpenRouter keys.",
            )
            together_key_box = gr.TextArea(
                label="Together AI API Keys",
                value=os.environ.get("TOGETHER_API_KEY", ""),
                placeholder="together_key1, together_key2...",
                lines=3,
                info="Paste multiple Together AI keys.",
            )
        with gr.Row():
            cerebras_key_box = gr.TextArea(
                label="Cerebras API Keys",
                value=os.environ.get("CEREBRAS_API_KEY", ""),
                placeholder="csk-key1, csk-key2...",
                lines=3,
                info="Paste multiple Cerebras keys.",
            )
            github_key_box = gr.TextArea(
                label="GitHub Models API Keys",
                value=os.environ.get("GITHUB_API_KEY", ""),
                placeholder="ghp_key1, ghp_key2...",
                lines=3,
                info="Paste multiple GitHub Models keys.",
            )
        with gr.Row():
            cloudflare_key_box = gr.TextArea(
                label="Cloudflare Workers AI API Keys",
                value=os.environ.get("CLOUDFLARE_API_KEY", ""),
                placeholder="account_id:token1, account_id:token2...",
                lines=2,
                info="Paste multiple Cloudflare AI keys (format: account_id:token or token).",
            )
            cohere_key_box = gr.TextArea(
                label="Cohere API Keys",
                value=os.environ.get("COHERE_API_KEY", ""),
                placeholder="cohere_key1, cohere_key2...",
                lines=2,
                info="Paste multiple Cohere keys.",
            )
            pexels_key_box = gr.TextArea(
                label="Pexels API Key (Context-Aware Vertical B-Roll)",
                value=os.environ.get("PEXELS_API_KEY", ""),
                placeholder="563492ad6f91700001000...",
                lines=2,
                info="Enables AI context-aware HD vertical video downloads for Split-Screen mode.",
            )

        with gr.Row():
            save_keys_btn = gr.Button("💾 Save API Keys permanently", variant="primary")
        save_status_box = gr.Markdown()

        save_keys_btn.click(
            fn=save_all_keys,
            inputs=[
                groq_key_box,
                gemini_key_box,
                openrouter_key_box,
                together_key_box,
                cerebras_key_box,
                github_key_box,
                cloudflare_key_box,
                cohere_key_box,
                pexels_key_box,
            ],
            outputs=[save_status_box],
        )

        auto_fallback_cb = gr.Checkbox(
            label="🔄 Enable Multi-Provider Auto-Fallback (Try next provider if all keys of current provider fail)",
            value=True,
        )

        def _wrapper(
            mode, url, keyword, dur, model, lang, vibe, sub_style,
            groq_key, gemini_key, openrouter_key, together_key, cerebras_key, github_key, cf_key, cohere_key, pexels_key,
            auto_fallback,
            face, subs, emoji, sfx, bar, jumpcut, ai_dir, ollama_fb,
            chk_split, chk_camo, chk_hook,
        ):
            for result in run_pipeline(
                mode, url, keyword, dur, model, lang, vibe, sub_style,
                groq_key, gemini_key, openrouter_key, together_key, cerebras_key, github_key, cf_key, cohere_key, pexels_key,
                auto_fallback,
                face, subs, emoji, sfx, bar, jumpcut, ai_dir, ollama_fb,
                chk_split, chk_camo, chk_hook,
            ):
                yield result

        run_btn.click(
            fn      = _wrapper,
            inputs  = [
                mode_radio, url_input, keyword_input,
                clip_dur_slider, model_radio, lang_dropdown,
                vibe_dropdown, subtitle_style,
                groq_key_box, gemini_key_box, openrouter_key_box, together_key_box, cerebras_key_box, github_key_box, cloudflare_key_box, cohere_key_box, pexels_key_box,
                auto_fallback_cb,
                face_crop_cb, subtitles_cb, emoji_cb, sfx_cb, progress_bar_cb,
                jumpcut_cb, ai_director_cb, chk_ollama_fallback,
                chk_split_screen, chk_camouflage, chk_ai_hook,
            ],
            outputs = [
                status_box,
                video_out_1,  video_out_2,  video_out_3,  video_out_4,  video_out_5,
                thumb_out_1,  thumb_out_2,  thumb_out_3,  thumb_out_4,  thumb_out_5,
                score_out_1,  score_out_2,  score_out_3,  score_out_4,  score_out_5,
                tags_out_1,   tags_out_2,   tags_out_3,   tags_out_4,   tags_out_5,
                titles_out_1, titles_out_2, titles_out_3, titles_out_4, titles_out_5,
                color_out,
            ],
        )

    with gr.Tab("🚀 Auto-Publish & Schedule"):
        gr.Markdown(
            """## 🚀 YouTube Shorts Auto-Publish & Scheduling (Browser Automation)

### 🤖 100x Browser Automation Engine (No API Quota Limits!)
Bypass official YouTube Data API quota limits by driving a persistent Playwright browser session directly.

**User Guide:**
* **Step 1:** Click **'🔑 Step 1: Login to YouTube'** below (A browser will open. Log in and wait for the dashboard to load, then close it).
* **Step 2:** Generate your video in the Studio tab.
* **Step 3:** Come back here, set a time (optional), and hit **'📤 Step 2: Auto-Upload Last Generated Video'**!
"""
        )

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["settings-panel"]):
                gr.Markdown("### 🔑 Step 1: Account Login")
                login_btn = gr.Button("🔑 Step 1: Login to YouTube", variant="secondary", size="lg")
                
                has_session = os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "youtube_session"))
                session_init = (
                    "✅ YouTube Browser Session Active! (youtube_session saved)"
                    if has_session
                    else "⚠️ Not Logged In — Click button above to launch browser & log in."
                )
                login_status = gr.Textbox(
                    label="Browser Session Status",
                    value=session_init,
                    interactive=False,
                    lines=3,
                )

            with gr.Column(scale=2):
                gr.Markdown("### 📤 Step 2: Video & Scheduling")

                def _get_output_mp4s():
                    if not os.path.exists(OUTPUT_DIR):
                        return []
                    files = [os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR) if f.endswith(".mp4")]
                    files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                    return files

                clips = _get_output_mp4s()
                default_clip = clips[0] if clips else None

                pub_clip_select = gr.Dropdown(
                    choices=clips,
                    value=default_clip,
                    label="Select Generated Video to Auto-Upload",
                    info="Defaults to the most recently rendered video in output folder.",
                )
                refresh_auto_clips_btn = gr.Button("🔄 Refresh Output Folder Clips", size="sm")

                pub_title = gr.Textbox(
                    label="Short Title",
                    placeholder="Leave blank to use filename/AI title (e.g. Dekho Kya Hua 🔥 #shorts)",
                    lines=2,
                )
                pub_desc = gr.Textbox(
                    label="Description (Optional)",
                    placeholder="Enter Short description...",
                    lines=3,
                )

                with gr.Row():
                    sched_date = gr.Textbox(
                        label="Schedule Date (YYYY-MM-DD)",
                        placeholder="Leave blank for instant publish",
                    )
                    sched_time = gr.Textbox(
                        label="Schedule Time (HH:MM)",
                        placeholder="e.g. 15:00",
                    )

                auto_upload_btn = gr.Button(
                    "📤 Step 2: Auto-Upload Last Generated Video",
                    variant="primary",
                    size="lg",
                )
                upload_log = gr.Textbox(
                    label="Automation Log & Result",
                    interactive=False,
                    lines=5,
                )

        gr.Markdown(
            """> ⚠️ **Getting an error or bot detection issue?** Don't worry! WhatsApp or Call our Developer Support at **8445945522** for instant help.""",
            elem_classes=["section-header"],
        )

        # ── Tab Event Handlers ────────────────────────────────────────────────
        def _on_login_click():
            return Youtubewright.login_youtube()

        login_btn.click(fn=_on_login_click, inputs=[], outputs=[login_status])

        def _on_refresh_auto_clips():
            clips = _get_output_mp4s()
            def_val = clips[0] if clips else None
            return gr.update(choices=clips, value=def_val)

        refresh_auto_clips_btn.click(fn=_on_refresh_auto_clips, inputs=[], outputs=[pub_clip_select])

        def _on_auto_upload_click(clip_choice, title_text, desc_text, date_text, time_text):
            target_video = clip_choice
            if not target_video:
                clips = _get_output_mp4s()
                if clips:
                    target_video = clips[0]

            if not target_video or not os.path.exists(target_video):
                return "❌ Error: No generated video found in output folder! Please generate a video in Studio tab first."

            title = (title_text or "").strip()
            if not title:
                title = os.path.splitext(os.path.basename(target_video))[0].replace("_", " ")

            res = Youtubewright.upload_short(
                video_path=target_video,
                title=title,
                description=desc_text,
                schedule_date=date_text,
                schedule_time=time_text,
            )
            return res.get("message", str(res))

        auto_upload_btn.click(
            fn=_on_auto_upload_click,
            inputs=[pub_clip_select, pub_title, pub_desc, sched_date, sched_time],
            outputs=[upload_log],
        )

    with gr.Tab("📖 Setup & User Guide"):
        gr.Markdown(
            """## Welcome to VizardOS AI 🚀
VizardOS AI is your completely free, open-source alternative to premium tools like Opus Clip and Vizard.ai. Here is how to get the best out of it:

### ⚙️ 1. Transcription Engines (The Brains)
We offer three ways to process your videos depending on your PC's power:
* **Groq Cloud (Recommended):** Blazing fast! Requires a free API key from `console.groq.com`. Put the key in the settings box, and it will auto-save. Uses 0% of your PC's GPU.
* **HF Space Cloud (100% Free):** No API key needed. It uses public Hugging Face servers to process your video. Great for low-end PCs, though it might take a minute if servers are busy.
* **Local Whisper (Offline):** Runs entirely on your own PC. Select `small` or `medium`. Requires a good Nvidia GPU (6GB+ VRAM).

### 🎨 2. Content Vibes & Subtitles
* **Vibe Selector:** Tell the AI Director what kind of clips to look for (Comedy, Sigma, Podcast, or General Viral). The AI will scan the context of the video and find exactly those moments.
* **MrBeast Dynamic Subtitles:** Creates word-by-word popping subtitles with emojis using Devanagari-safe fonts (`Nirmala UI`/`Mangal`) so Hindi spelling is always 100% perfect.

### 💡 Pro-Tips for Creators
* **Auto-Thumbnails:** Along with your 5 viral clips, VizardOS automatically generates 5 ready-to-upload YouTube Short thumbnails based on the best frame and AI-generated clickbait titles.
* **Language:** Works perfectly for both English and Hindi videos!""",
            elem_classes=["guide-tab"],
        )

    gr.Markdown(
        "---\n"
        "**✂️ VizardOS AI — Open-Source Shorts Generator**\n\n"
        "**Stack:** yt-dlp · Groq whisper-large-v3 · HF Whisper Space · "
        "faster-whisper (local) · Groq/Llama 3.3 AI Director · "
        "YOLOv8n + ByteTrack · Auto jump-cuts · FFmpeg · Pillow\n\n"
        "**Duplicate guard:** `processed_history.json` — every clipped video is recorded.  "
        "**Quality:** fade-in/out · unsharp HDR · CRF 18 final pass."
    )


# ---------------------------------------------------------------------------
# Pipe ── Main Entrypoint for Gradio UI
# ---------------------------------------------------------------------------

def _silence_winerror_10054(loop, context):
    """Suppress the harmless [WinError 10054] ConnectionResetError spam that
    Gradio's asyncio event loop emits whenever a browser tab closes mid-stream
    on Windows.  All other errors are forwarded to the default handler."""
    exc = context.get("exception")
    if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
        return   # silently swallow
    loop.default_exception_handler(context)


if __name__ == "__main__":
    try:
        asyncio.get_event_loop().set_exception_handler(_silence_winerror_10054)
    except RuntimeError:
        pass   # no running loop yet — Gradio creates its own; handler set below

    demo.queue(max_size=3).launch(
        server_name = "0.0.0.0",
        server_port = 7860,
        share       = False,
        inbrowser   = True,
        theme       = THEME,
        css         = CSS,
    )
