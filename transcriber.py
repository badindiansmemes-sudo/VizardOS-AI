"""
transcriber.py — Runs faster-whisper to get word-level timestamps.
Uses 'base' model on CUDA (falls back to CPU) for low VRAM usage.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRICT LANGUAGE POLICY — NO URDU OUTPUT (ever)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The Whisper model's auto-detection frequently confuses spoken Hindi
with Urdu (they share phonemes) and outputs Arabic/Nastaliq script
instead of Devanagari.  Two layers prevent this:

  Layer 1 — Parameter lock  (primary defence):
      Both "Hindi" and "English (Translate)" explicitly pass
      language="hi" to faster-whisper.  This bypasses the language
      detector entirely — the acoustic model is pinned to Hindi and
      only emits Devanagari or romanised Hindi tokens.

  Layer 2 — Runtime language guard  (secondary defence):
      After transcription, info.language is inspected.  If
      faster-whisper somehow reports "ur", the whole transcription is
      re-run with language="hi" hard-coded.

NOTE: A custom Unicode scrubber (Layer 3) was deliberately removed.
Custom regex character ranges targeting Arabic codepoints proved too
aggressive — they matched Devanagari tokens as well, deleting the
entire Hindi transcript.  Layers 1 & 2 are sufficient.

Valid subtitle_lang values and their faster-whisper mapping:
  "Hindi"               → language="hi"                  (Devanagari)
  "English (Translate)" → language="hi", task="translate" (English)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import gc
import os
import re
import subprocess
import tempfile
from typing import Optional
from faster_whisper import WhisperModel


# ---------------------------------------------------------------------------
# Subtitle-language → faster-whisper kwargs
# ---------------------------------------------------------------------------
# IMPORTANT: "Auto" is intentionally absent.  Both options pin language="hi"
# so Whisper NEVER runs its language detector (which would risk outputting Urdu).
# ---------------------------------------------------------------------------
_LANG_KWARGS: dict[str, dict] = {
    # Devanagari output — Whisper acoustic model locked to Hindi
    "Hindi": {
        "language": "hi",
    },
    # English subtitles — still lock the *source* language to Hindi so the
    # detector cannot wander to Urdu, then translate to English
    "English (Translate)": {
        "language": "hi",
        "task": "translate",
    },
}

# Default used when subtitle_lang is unrecognised or missing
_DEFAULT_KWARGS = {"language": "hi"}


# ---------------------------------------------------------------------------
# Model singleton
# ---------------------------------------------------------------------------
_model: Optional[WhisperModel] = None
_model_size_loaded: str = ""
_forced_cpu: bool = False   # sticky — once a CUDA lib load fails, stop retrying CUDA


def _get_model(model_size: str = "base", force_cpu: bool = False) -> WhisperModel:
    global _model, _model_size_loaded, _forced_cpu
    want_cpu = force_cpu or _forced_cpu
    cache_key = f"{model_size}:{'cpu' if want_cpu else 'cuda'}"

    if _model is None or _model_size_loaded != cache_key:
        _model = None          # release reference before loading new one
        if want_cpu:
            _model = WhisperModel(model_size, device="cpu", compute_type="int8")
        else:
            try:
                _model = WhisperModel(model_size, device="cuda", compute_type="float16")
            except Exception:
                _model = WhisperModel(model_size, device="cpu", compute_type="int8")
                _forced_cpu = True
                cache_key = f"{model_size}:cpu"
        _model_size_loaded = cache_key
    return _model


def _is_cuda_lib_error(exc: Exception) -> bool:
    """Detect the class of error where CUDA 'looks' available (so the model
    constructor doesn't raise) but the actual CUDA/cuBLAS/cuDNN DLLs fail to
    load once real inference runs — this only surfaces on the first .encode()
    call, not at WhisperModel() construction time, so it must be caught here."""
    msg = str(exc).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "dll", "libcu"))


# ---------------------------------------------------------------------------
# Core transcription
# ---------------------------------------------------------------------------

def _run_transcription(model: WhisperModel, video_path: str, kwargs: dict) -> tuple:
    """
    Execute one faster-whisper transcription pass and materialise the lazy
    generator into concrete Python objects.  Returns (segments_list, info).
    """
    segments_raw, info = model.transcribe(
        video_path,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
        **kwargs,
    )
    # faster-whisper returns a lazy generator — consume it fully here so the
    # model stays loaded and we can inspect info.language before deciding
    # whether to re-run.
    segments = list(segments_raw)
    return segments, info


def transcribe(
    video_path: str,
    model_size: str = "base",
    subtitle_lang: str = "Hindi",
) -> dict:
    """
    Transcribe audio from a video file and return structured word-level data.

    Args:
        video_path:    Path to the video/audio file.
        model_size:    "base" (fast, low VRAM) or "small" (more accurate).
        subtitle_lang: "Hindi"  or  "English (Translate)".
                       "Auto" is no longer accepted — it is silently remapped
                       to "Hindi" to prevent Urdu auto-detection.

    Returns:
        {
          "full_text": str,       # complete Devanagari or English transcript
          "segments":  [...],     # segment dicts with word-level timestamps
          "language":  str,       # language code reported by faster-whisper
          "duration":  float,     # total audio duration in seconds
        }

    Raises:
        RuntimeError: if faster-whisper still reports language="ur" after
                      both the parameter pin (Layer 1) and the forced
                      re-transcription (Layer 2).
    """
    # ── Safety remap: treat "Auto" as "Hindi" (Layer 1 backstop) ────────────
    if subtitle_lang not in _LANG_KWARGS:
        print(
            f"[Transcriber] ⚠️  Unknown subtitle_lang='{subtitle_lang}'. "
            "Defaulting to 'Hindi' to prevent Urdu auto-detection."
        )
        subtitle_lang = "Hindi"

    lang_kwargs = _LANG_KWARGS[subtitle_lang]
    model       = _get_model(model_size)

    # ── Layer 1: pinned language transcription ───────────────────────────────
    print(f"[Transcriber] Running with kwargs: {lang_kwargs}")
    try:
        segments_raw, info = _run_transcription(model, video_path, lang_kwargs)
    except Exception as exc:
        if _is_cuda_lib_error(exc):
            # The CUDA DLLs (cublas64_12.dll / cudnn*.dll) aren't on PATH —
            # WhisperModel(device="cuda") itself didn't raise (CTranslate2
            # only touches those DLLs on the first real .encode() call), so
            # this is the first point we can catch it. Reload on CPU and
            # retry the exact same request rather than crashing the run.
            print(
                f"[Transcriber] ⚠️  CUDA library failed to load ({exc}). "
                "Reloading Whisper on CPU (int8) and retrying — this run will "
                "be slower but will complete. Fix your CUDA/cuDNN install to "
                "get GPU speed back on future runs."
            )
            global _forced_cpu
            _forced_cpu = True
            model = _get_model(model_size, force_cpu=True)
            segments_raw, info = _run_transcription(model, video_path, lang_kwargs)
        else:
            raise

    # ── Layer 2: runtime Urdu guard ──────────────────────────────────────────
    if info.language == "ur":
        print(
            "[Transcriber] ⚠️  faster-whisper reported language='ur' despite "
            "language='hi' pin.  Re-running with hard-coded Hindi override …"
        )
        forced_kwargs = {**lang_kwargs, "language": "hi"}
        segments_raw, info = _run_transcription(model, video_path, forced_kwargs)

        if info.language == "ur":
            raise RuntimeError(
                "faster-whisper is still outputting Urdu after two forced "
                "passes with language='hi'.  This is a model-level failure — "
                "please use the 'small' model or update faster-whisper."
            )

    # ── Materialise segments — no custom scrubbing, trust faster-whisper ────
    # Layer 1 (language="hi") guarantees the model emits Hindi/Devanagari.
    # Any post-hoc regex scrubber risks matching valid Devanagari codepoints
    # and deleting the entire transcript, so we do NOT apply one here.
    segments: list[dict] = []
    all_words: list[str] = []

    for seg in segments_raw:
        words = []
        if seg.words:
            for w in seg.words:
                words.append({
                    "word":        w.word.strip(),
                    "start":       round(w.start, 3),
                    "end":         round(w.end, 3),
                    "probability": round(w.probability, 3),
                })
                all_words.append(w.word.strip())

        segments.append({
            "start": round(seg.start, 3),
            "end":   round(seg.end, 3),
            "text":  seg.text.strip(),
            "words": words,
        })

    return {
        "full_text": " ".join(all_words),
        "segments":  segments,
        "language":  info.language,
        "duration":  round(info.duration, 3),
    }


def unload_model() -> None:
    """Release the singleton model and free GPU memory."""
    global _model
    _model = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


# ---------------------------------------------------------------------------
# Groq Cloud Whisper (zero VRAM — runs on Groq's LPU)
# ---------------------------------------------------------------------------

def _map_groq_response(response, *, language_hint: str = "hi") -> dict:
    """
    Convert a Groq verbose_json transcription/translation response into the
    same dict shape returned by transcribe() above.
    """
    def _attr(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _word_entry(w) -> dict | None:
        word_text = (_attr(w, "word") or "").strip()
        if not word_text:
            return None
        return {
            "word":        word_text,
            "start":       round(float(_attr(w, "start", 0)), 3),
            "end":         round(float(_attr(w, "end", 0)), 3),
            "probability": round(float(_attr(w, "probability", 1.0) or 1.0), 3),
        }

    segments_raw = _attr(response, "segments") or []
    words_top_raw = _attr(response, "words") or []
    words_top = [e for e in (_word_entry(w) for w in words_top_raw) if e]

    segments: list[dict] = []
    all_words: list[str] = []

    if segments_raw:
        for seg in segments_raw:
            words = []
            for w in _attr(seg, "words") or []:
                entry = _word_entry(w)
                if entry:
                    words.append(entry)

            seg_start = round(float(_attr(seg, "start", 0)), 3)
            seg_end   = round(float(_attr(seg, "end", 0)), 3)

            # Groq often returns word timestamps only at the top level when
            # timestamp_granularities includes "word" — distribute them in.
            if not words and words_top:
                words = [
                    w for w in words_top
                    if w["start"] >= seg_start - 0.05 and w["start"] < seg_end + 0.05
                ]

            seg_text = (_attr(seg, "text") or "").strip()
            if not seg_text and words:
                seg_text = " ".join(w["word"] for w in words)

            for w in words:
                all_words.append(w["word"])

            segments.append({
                "start": seg_start,
                "end":   seg_end,
                "text":  seg_text,
                "words": words,
            })
    elif words_top:
        # word-only granularity — group into pseudo-segments on long pauses
        current_words: list[dict] = []
        gap_threshold = 1.0

        for entry in words_top:
            if current_words and (entry["start"] - current_words[-1]["end"]) > gap_threshold:
                segments.append({
                    "start": current_words[0]["start"],
                    "end":   current_words[-1]["end"],
                    "text":  " ".join(wd["word"] for wd in current_words),
                    "words": current_words,
                })
                all_words.extend(wd["word"] for wd in current_words)
                current_words = []
            current_words.append(entry)

        if current_words:
            segments.append({
                "start": current_words[0]["start"],
                "end":   current_words[-1]["end"],
                "text":  " ".join(wd["word"] for wd in current_words),
                "words": current_words,
            })
            all_words.extend(wd["word"] for wd in current_words)

    full_text = (_attr(response, "text") or "").strip()
    if not full_text:
        full_text = " ".join(all_words)

    language = _attr(response, "language") or language_hint
    duration = _attr(response, "duration")
    if duration is None and segments:
        duration = segments[-1]["end"]
    duration = round(float(duration or 0), 3)

    return {
        "full_text": full_text,
        "segments":  segments,
        "language":  language,
        "duration":  duration,
    }


def _groq_api_transcribe(mp3_path: str, api_key: str, subtitle_lang: str) -> dict:
    """
    One Groq Whisper request with parameters matching Groq's documented API.

    Official pattern: pass an open binary file handle, response_format=
    verbose_json, and timestamp_granularities=["word", "segment"] (both —
    word-only can 500 / omit segment metadata on Groq).
    """
    from groq import Groq

    client = Groq(api_key=api_key, timeout=120.0)
    is_translate = subtitle_lang == "English (Translate)"

    with open(mp3_path, "rb") as audio_file:
        # Filename in the multipart tuple is required so Groq detects audio/mpeg.
        file_tuple = ("audio.mp3", audio_file.read())

        if is_translate:
            # translations.create does NOT document timestamp_granularities —
            # passing it has been observed to trigger 500s. Use verbose_json only.
            response = client.audio.translations.create(
                file=file_tuple,
                model="whisper-large-v3",
                response_format="verbose_json",
                temperature=0.0,
                timeout=120.0,
            )
            language_hint = "en"
        else:
            response = client.audio.transcriptions.create(
                file=file_tuple,
                model="whisper-large-v3",
                language="hi",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"],
                temperature=0.0,
                timeout=120.0,
            )
            language_hint = "hi"

    return _map_groq_response(response, language_hint=language_hint)


def transcribe_with_groq(video_path: str, subtitle_lang: str = "Hindi") -> dict:
    """
    Transcribe via Groq's whisper-large-v3 API — zero local VRAM, excellent
    Hindi Devanagari accuracy.  Audio is extracted to a tiny 32 kbps MP3 first
    so even long videos stay under Groq's 25 MB upload limit.

    On any Groq/API failure, automatically falls back to local faster-whisper
    medium so the pipeline never halts.

    Returns the same dict shape as transcribe().
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print(
            "[Transcriber/Groq] ⚠️ GROQ_API_KEY missing. "
            "Automatically falling back to local 'medium' model..."
        )
        return transcribe(
            video_path,
            model_size="medium",
            subtitle_lang=subtitle_lang,
        )

    tmp_mp3 = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_mp3.close()
    mp3_path = tmp_mp3.name

    try:
        try:
            print("[Transcriber/Groq] Extracting compressed audio for cloud upload …")
            extract = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", video_path,
                    "-vn",
                    "-acodec", "libmp3lame",
                    "-ab", "32k",
                    mp3_path,
                ],
                capture_output=True,
                text=True,
            )
            if extract.returncode != 0:
                raise RuntimeError(
                    f"[Transcriber/Groq] ffmpeg audio extract failed:\n"
                    f"{extract.stderr[-2000:]}"
                )

            mp3_size_mb = os.path.getsize(mp3_path) / (1024 * 1024)
            print(
                f"[Transcriber/Groq] MP3 ready ({mp3_size_mb:.1f} MB) — "
                "sending to whisper-large-v3 …"
            )

            result = _groq_api_transcribe(mp3_path, api_key, subtitle_lang)
            print(
                f"[Transcriber/Groq] ✅ Done — {len(result['segments'])} segments, "
                f"{len(result['full_text'].split())} words, "
                f"lang='{result['language']}'"
            )
            return result
        except Exception as exc:
            # Catch InternalServerError / APIStatusError / anything else —
            # never crash the pipeline on a flaky cloud Whisper call.
            err_name = type(exc).__name__
            print(
                "[Transcriber/Groq] ⚠️ Groq API failed (Server Error). "
                "Automatically falling back to local 'medium' model..."
            )
            print(f"[Transcriber/Groq]    ({err_name}: {exc})")
            return transcribe(
                video_path,
                model_size="medium",
                subtitle_lang=subtitle_lang,
            )
    finally:
        try:
            os.remove(mp3_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Hugging Face Space Whisper (free cloud — zero local VRAM)
# ---------------------------------------------------------------------------

HF_WHISPER_SPACE = "hf-audio/whisper-large-v3"


def _audio_duration_seconds(audio_path: str) -> float:
    """Return audio duration in seconds via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return 0.0
    try:
        return max(0.0, float(probe.stdout.strip()))
    except ValueError:
        return 0.0


def _extract_compressed_mp3(video_path: str) -> tuple[str, float]:
    """Extract a tiny 32 kbps MP3 and return (path, duration_seconds)."""
    tmp_mp3 = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_mp3.close()
    mp3_path = tmp_mp3.name

    extract = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "libmp3lame",
            "-ab", "32k",
            mp3_path,
        ],
        capture_output=True,
        text=True,
    )
    if extract.returncode != 0:
        try:
            os.remove(mp3_path)
        except OSError:
            pass
        raise RuntimeError(
            f"[Transcriber] ffmpeg audio extract failed:\n"
            f"{extract.stderr[-2000:]}"
        )

    duration = _audio_duration_seconds(mp3_path)
    return mp3_path, duration


def _normalize_hf_raw_result(result) -> str:
    """Coerce any HF Space return value into a single transcript string."""
    if result is None:
        return ""

    if isinstance(result, str):
        return result.strip()

    if isinstance(result, dict):
        text = result.get("text")
        if isinstance(text, str):
            return text.strip()
        chunks = result.get("chunks")
        if isinstance(chunks, list):
            parts = []
            for chunk in chunks:
                if isinstance(chunk, dict):
                    parts.append(str(chunk.get("text", "")).strip())
                else:
                    parts.append(str(chunk).strip())
            return " ".join(p for p in parts if p)

    if isinstance(result, (list, tuple)):
        for item in reversed(result):
            if isinstance(item, str) and item.strip():
                return item.strip()
        return str(result[-1]).strip() if result else ""

    return str(result).strip()


def _build_transcript_from_plain_text(
    text: str,
    duration: float,
    *,
    language: str = "hi",
) -> dict:
    """
    Build the standard transcript dict when the Space returns text only
    (no word timestamps). Words are distributed evenly within sentence-based
    segments so subtitles and jump-cuts keep working.
    """
    text = (text or "").strip()
    if not text:
        return {
            "full_text": "",
            "segments":  [],
            "language":  language,
            "duration":  round(duration, 3),
        }

    # Split on Latin / Devanagari sentence boundaries.
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?।])\s+", text)
        if s.strip()
    ]
    if not sentences:
        sentences = [text]

    if duration <= 0:
        duration = max(len(text.split()) * 0.35, 1.0)

    segments: list[dict] = []
    all_words: list[str] = []
    time_cursor = 0.0
    total_chars = sum(len(s) for s in sentences) or 1

    for sent in sentences:
        sent_words = sent.split()
        if not sent_words:
            continue

        seg_duration = (len(sent) / total_chars) * duration
        seg_start = time_cursor
        seg_end = min(time_cursor + seg_duration, duration)
        if seg_end <= seg_start:
            seg_end = min(seg_start + 0.25 * len(sent_words), duration)

        word_slot = (seg_end - seg_start) / len(sent_words)
        words: list[dict] = []
        for i, word in enumerate(sent_words):
            w_start = seg_start + i * word_slot
            w_end = seg_start + (i + 1) * word_slot
            words.append({
                "word":        word,
                "start":       round(w_start, 3),
                "end":         round(w_end, 3),
                "probability": 1.0,
            })
            all_words.append(word)

        segments.append({
            "start": round(seg_start, 3),
            "end":   round(seg_end, 3),
            "text":  sent,
            "words": words,
        })
        time_cursor = seg_end

    return {
        "full_text": " ".join(all_words),
        "segments":  segments,
        "language":  language,
        "duration":  round(duration, 3),
    }


def _hf_space_predict(mp3_path: str, subtitle_lang: str) -> str:
    """
    Call a public HF Whisper Space via gradio_client.
    Tries hf-audio/whisper-large-v3 first, then sanchit-gandhi/whisper-jax.
    """
    from gradio_client import Client, handle_file

    task = "translate" if subtitle_lang == "English (Translate)" else "transcribe"
    audio = handle_file(mp3_path)

    space_candidates = [
        HF_WHISPER_SPACE,
        "sanchit-gandhi/whisper-jax",
    ]

    last_err: Exception | None = None

    for space_id in space_candidates:
        try:
            print(f"[Transcriber/HF] Connecting to Space '{space_id}' …")
            client = Client(space_id)

            endpoint_names: list[str] = []
            try:
                api_info = client.view_api(return_format="dict") or {}
                named = api_info.get("named_endpoints", {})
                for name in named:
                    low = name.lower()
                    if "transcribe" in low and "yt" not in low and "_2" not in low:
                        endpoint_names.append(name)
            except Exception:
                pass

            # TabbedInterface on hf-audio: file-upload tab is usually transcribe_1.
            endpoint_names.extend([
                "/transcribe_1",
                "/transcribe",
                "/predict_1",
                "/predict",
            ])

            seen: set[str] = set()
            for api_name in endpoint_names:
                if api_name in seen:
                    continue
                seen.add(api_name)
                try:
                    print(f"[Transcriber/HF]   trying api_name={api_name} …")
                    result = client.predict(audio, task, api_name=api_name)
                    text = _normalize_hf_raw_result(result)
                    if text:
                        return text
                except Exception as exc:
                    last_err = exc
                    continue

            raise RuntimeError(
                f"No HF Space endpoint returned transcript text ({last_err})"
            )
        except Exception as exc:
            last_err = exc
            print(f"[Transcriber/HF]   Space '{space_id}' failed: {exc}")
            continue

    raise RuntimeError(f"All HF Whisper Spaces failed: {last_err}")


def transcribe_with_hf_space(video_path: str, subtitle_lang: str = "Hindi") -> dict:
    """
    Transcribe via a free public Hugging Face Whisper Space — zero local VRAM.

    On failure or queue timeout, automatically falls back to local faster-whisper
    medium so the pipeline never halts.

    Returns the same dict shape as transcribe().
    """
    mp3_path: str | None = None

    try:
        try:
            print("[Transcriber/HF] Extracting compressed audio for HF Space upload …")
            mp3_path, duration = _extract_compressed_mp3(video_path)
            mp3_size_mb = os.path.getsize(mp3_path) / (1024 * 1024)
            print(
                f"[Transcriber/HF] MP3 ready ({mp3_size_mb:.1f} MB, "
                f"{duration:.1f}s) — sending to HF Whisper Space …"
            )

            text = _hf_space_predict(mp3_path, subtitle_lang)
            language = "en" if subtitle_lang == "English (Translate)" else "hi"
            result = _build_transcript_from_plain_text(
                text,
                duration,
                language=language,
            )
            print(
                f"[Transcriber/HF] ✅ Done — {len(result['segments'])} segments, "
                f"{len(result['full_text'].split())} words, lang='{result['language']}'"
            )
            return result
        except Exception as exc:
            err_name = type(exc).__name__
            print(
                "[Transcriber/HF] ⚠️ HF Space unavailable. "
                "Falling back to local 'medium' model..."
            )
            print(f"[Transcriber/HF]    ({err_name}: {exc})")
            return transcribe(
                video_path,
                model_size="medium",
                subtitle_lang=subtitle_lang,
            )
    finally:
        if mp3_path:
            try:
                os.remove(mp3_path)
            except OSError:
                pass
