"""
video_editor.py — Orchestrates all FFmpeg operations sequentially to keep
                  memory usage flat on a 12 GB VRAM / 32 GB RAM machine.

Pipeline (each step writes a temp file, then the next step reads it):
  1. Cut raw clip from source video                    → temp_cut.mp4
  2. [Optional] YOLOv8n + ByteTrack dynamic 9:16 crop → temp_cropped.mp4
  3. [Optional] Burn ASS subtitles                     → temp_subbed.mp4
  4. [Optional] Mix in local SFX                       → temp_sfxed.mp4
  5. Final polish — ALWAYS runs:
       • Fade-in  0.2 s at clip start  (smooth jump-cut entry)
       • Fade-out 0.2 s at clip end    (smooth jump-cut exit)
       • unsharp  5×5, luma 0.8        (edge sharpening / HDR crispness)
       • eq       saturation=1.3, contrast=1.05  (colour pop)
       • [Optional] TikTok progress bar via drawbox

Step 2 uses smart_tracker.track_and_smooth() to obtain a per-frame smoothed
player centre-X, then writes every cropped frame via cv2.VideoWriter and
finally muxes the audio back with a single FFmpeg call.

build_all_clips() iterates over multiple (start, end, score) tuples and
calls build_clip() for each one sequentially, returning a list of paths.
"""

import torch  # MUST be the first import — pins PyTorch's cuDNN DLLs before any
              # ctranslate2 / faster-whisper code can load a conflicting version.
import os
import gc
import re
import random
import subprocess
import tempfile
import shutil
import concurrent.futures
import cv2
from typing import List, Dict, Optional

from subtitle_builder import build_ass_subtitles, build_word_highlight_subtitles, EMOJI_MAP
from clipper          import get_clip_segments
import jump_cutter

# ---------------------------------------------------------------------------
# Force ALL temp files onto the D: drive project folder.
# Without this, tempfile.mkdtemp() writes to C:\Users\...\AppData\Local\Temp,
# which can fill the system drive and trigger [WinError 1455] paging-file
# exhaustion when writing 1080×1920 mp4v intermediate files.
# ---------------------------------------------------------------------------
_LOCAL_TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(_LOCAL_TEMP, exist_ok=True)
tempfile.tempdir = _LOCAL_TEMP

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
SFX_DIR    = os.path.join(os.path.dirname(__file__), "sfx")
BGM_DIR    = os.path.join(os.path.dirname(__file__), "bgm")
SPLIT_DIR  = os.path.join(os.path.dirname(__file__), "split_videos")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SFX_DIR,    exist_ok=True)
os.makedirs(BGM_DIR,    exist_ok=True)
os.makedirs(SPLIT_DIR,  exist_ok=True)


import urllib.request
import ssl
import json
import time

def fetch_pexels_video_urls(visual_keyword: str = "relaxing nature", pexels_api_key: Optional[str] = None) -> List[str]:
    """
    Query Pexels Video Search API for vertical (portrait) B-roll matching visual_keyword.
    API endpoint: https://api.pexels.com/videos/search?query={keyword}&per_page=5&orientation=portrait
    Header: {"Authorization": PEXELS_API_KEY}
    """
    key = (pexels_api_key or "").strip() or os.environ.get("PEXELS_API_KEY", "").strip() or os.getenv("PEXELS_API_KEY", "").strip()
    if not key:
        print("[PexelsAPI] ⚠️ No PEXELS_API_KEY found in environment or API Vault.")
        return []

    import urllib.parse
    query_str = urllib.parse.quote(visual_keyword or "relaxing nature")
    url = f"https://api.pexels.com/videos/search?query={query_str}&per_page=5&orientation=portrait"

    headers = {
        "Authorization": key,
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    ssl_ctx = ssl._create_unverified_context()

    try:
        print(f"[PexelsAPI] 🌐 Querying Pexels for context-aware vertical B-roll: '{visual_keyword}'...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, context=ssl_ctx, timeout=12.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            videos = data.get("videos", [])
            download_links = []
            for vid in videos:
                files = vid.get("video_files", [])
                best_link = None
                for vf in files:
                    if vf.get("file_type") == "video/mp4" and vf.get("link"):
                        h = vf.get("height", 0)
                        w = vf.get("width", 0)
                        if h >= 1280 or h > w:
                            best_link = vf["link"]
                            break
                if not best_link and files:
                    for vf in files:
                        if vf.get("link") and vf.get("file_type") == "video/mp4":
                            best_link = vf["link"]
                            break
                if best_link:
                    download_links.append(best_link)
            if download_links:
                print(f"[PexelsAPI] ✅ Found {len(download_links)} vertical video candidate(s) on Pexels!")
            return download_links
    except Exception as exc:
        print(f"[PexelsAPI] ⚠️ Pexels API request failed ({exc}).")
        return []


def ensure_split_videos_exist(visual_keyword: str = "relaxing nature", pexels_api_key: Optional[str] = None) -> None:
    """
    Context-Aware Auto-Background Downloader via Pexels API:
    Queries Pexels API using visual_keyword for HD vertical B-roll.
    """
    os.makedirs(SPLIT_DIR, exist_ok=True)
    valid_exts = (".mp4", ".mov", ".mkv", ".webm")
    existing_files = [
        f for f in os.listdir(SPLIT_DIR)
        if f.lower().endswith(valid_exts) and os.path.getsize(os.path.join(SPLIT_DIR, f)) > 0
    ]

    if len(existing_files) >= 3:
        return

    print(f"[AutoFetcher] 📥 split_videos/ has {len(existing_files)}/3 videos. Fetching context-aware B-roll for '{visual_keyword}'...")

    ssl_ctx = ssl._create_unverified_context()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

    target_urls = fetch_pexels_video_urls(visual_keyword, pexels_api_key)
    if not target_urls:
        print("[AutoFetcher] ⚠️ No Pexels B-roll URLs fetched. Ensure PEXELS_API_KEY is configured.")
        return

    downloaded = 0
    for idx, url in enumerate(target_urls, start=1):
        dest_path = os.path.join(SPLIT_DIR, f"context_bg_{int(time.time())}_{idx}.mp4")
        try:
            print(f"[AutoFetcher] 🌐 Downloading Pexels B-roll video #{idx}...")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=60.0) as resp, open(dest_path, "wb") as out_f:
                out_f.write(resp.read())
            if os.path.exists(dest_path) and os.path.getsize(dest_path) > 10000:
                print(f"[AutoFetcher] ✅ Downloaded background video #{idx} successfully!")
                downloaded += 1
            else:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
        except Exception as exc:
            print(f"[AutoFetcher] ⚠️ Could not download {url}: {exc}")
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except OSError:
                    pass

        if downloaded >= 3:
            break

    existing_files = [
        f for f in os.listdir(SPLIT_DIR)
        if f.lower().endswith(valid_exts) and os.path.getsize(os.path.join(SPLIT_DIR, f)) > 0
    ]
    if existing_files:
        print(f"[AutoFetcher] ✅ Split-screen video pool ready ({len(existing_files)} file(s) available).")
    else:
        print("[AutoFetcher] ⚠️ AutoFetcher could not download background videos. Will fallback to blurred dual split.")


def _find_random_bgm() -> Optional[str]:
    """Pick a random audio file from bgm/ directory if present."""
    if not os.path.exists(BGM_DIR):
        return None
    valid_exts = (".mp3", ".wav", ".m4a", ".aac", ".ogg")
    files = [os.path.join(BGM_DIR, f) for f in os.listdir(BGM_DIR) if f.lower().endswith(valid_exts)]
    return random.choice(files) if files else None


def _find_random_split_video(
    used_backgrounds: Optional[List[str]] = None,
    visual_keyword: str = "relaxing nature",
    pexels_api_key: Optional[str] = None,
) -> Optional[str]:
    """
    Pick a 100% unique MP4 video from split_videos/ directory for batch generation.
    Triggers context-aware fetch using visual_keyword & pexels_api_key if pool is low.
    """
    ensure_split_videos_exist(visual_keyword=visual_keyword, pexels_api_key=pexels_api_key)
    if not os.path.exists(SPLIT_DIR):
        return None

    valid_exts = (".mp4", ".mov", ".mkv", ".avi", ".webm")
    all_files = [
        os.path.join(SPLIT_DIR, f) for f in os.listdir(SPLIT_DIR)
        if f.lower().endswith(valid_exts) and os.path.getsize(os.path.join(SPLIT_DIR, f)) > 0
    ]
    if not all_files:
        return None

    if used_backgrounds is None:
        used_backgrounds = []

    available = [f for f in all_files if f not in used_backgrounds]

    if not available:
        print("[Editor] 🔄 Resetting used background tracker (all available split videos used once in this batch).")
        used_backgrounds.clear()
        available = list(all_files)

    chosen = random.choice(available)
    used_backgrounds.append(chosen)
    return chosen


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ffmpeg(*args, desc: str = "ffmpeg"):
    """Run an ffmpeg command, raising RuntimeError on non-zero exit."""
    cmd = ["ffmpeg", "-y", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"[{desc}] ffmpeg failed:\n{result.stderr[-2000:]}"
        )


FORCE_NVENC = os.environ.get("FORCE_NVENC", "True").lower() in ("true", "1", "yes")
_NVENC_CACHE: Optional[bool] = None

def is_nvenc_available() -> bool:
    """
    Check if NVIDIA h264_nvenc hardware encoder is supported on this machine.
    If FORCE_NVENC is True, directly returns True without OS subprocess check.
    """
    global _NVENC_CACHE
    if FORCE_NVENC:
        return True

    if _NVENC_CACHE is not None:
        return _NVENC_CACHE

    try:
        cmd = ["ffmpeg", "-encoders"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if "h264_nvenc" in res.stdout:
            test_cmd = [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=1",
                "-c:v", "h264_nvenc", "-f", "null", "-"
            ]
            test_res = subprocess.run(test_cmd, capture_output=True, text=True, timeout=5)
            _NVENC_CACHE = (test_res.returncode == 0)
        else:
            _NVENC_CACHE = False
    except Exception as exc:
        print(f"[Editor] NVENC probe failed ({exc}) — falling back to CPU libx264.")
        _NVENC_CACHE = False

    return _NVENC_CACHE


def get_video_codec_args() -> list[str]:
    """
    Ultra-Crisp HD Encoding settings:
    If NVENC hardware GPU available: -c:v h264_nvenc -preset p6 -cq 18 -b:v 12M -maxrate 16M -r 30
    Otherwise:                      -c:v libx264 -preset fast -crf 18 -b:v 12M -maxrate 16M -r 30
    """
    if is_nvenc_available():
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p6",
            "-cq", "18",
            "-b:v", "12M",
            "-maxrate", "16M",
            "-bufsize", "24M",
            "-r", "30",
            "-pix_fmt", "yuv420p",
        ]
    else:
        return [
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-b:v", "12M",
            "-maxrate", "16M",
            "-bufsize", "24M",
            "-r", "30",
            "-pix_fmt", "yuv420p",
        ]


def _normalise(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def _find_sfx(keywords: List[str]) -> str | None:
    """
    Check whether any keyword maps to a local SFX file in the sfx/ folder.
    Looks for <keyword>.mp3 / .wav / .ogg.
    """
    sfx_triggers = {"boom", "shock", "shocked", "explosion", "surprise", "fire", "alert"}
    for kw in keywords:
        norm = _normalise(kw)
        if norm in sfx_triggers:
            for ext in (".mp3", ".wav", ".ogg", ".aac"):
                candidate = os.path.join(SFX_DIR, norm + ext)
                if os.path.exists(candidate):
                    return candidate
            # Also check generic "boom.mp3" etc. in sfx root
            for fname in os.listdir(SFX_DIR):
                if os.path.splitext(fname)[0].lower() == norm:
                    return os.path.join(SFX_DIR, fname)
    return None


# ---------------------------------------------------------------------------
# Step 1: Cut
# ---------------------------------------------------------------------------

def cut_clip(
    source: str, start: float, end: float, out: str
) -> str:
    """Extract [start, end] from source into out without re-encoding (fast)."""
    duration = end - start
    _ffmpeg(
        "-ss", str(start),
        "-i", source,
        "-t",  str(duration),
        # Copy streams — instant, no quality loss
        "-c",  "copy",
        "-avoid_negative_ts", "make_zero",
        out,
        desc="cut",
    )
    return out


# ---------------------------------------------------------------------------
# Step 2: YOLOv8n + ByteTrack dynamic 9:16 crop
# ---------------------------------------------------------------------------

def crop_to_vertical(source: str, clip_start: float, clip_end: float, out: str) -> str:
    """
    Crisp Vizard-style layout engine:
      1. Anchor/Face Focus: When YOLO detects an anchor (quality >= 15%), compute a 9:16 crop
         window centered on the person, scaled via cv2.INTER_LANCZOS4 + unsharp filter.
      2. Smart Split Blur Layout: If full crop would cut off the scene drastically (quality < 15%),
         use modern split layout:
         - Background: Scaled to 1080x1920, heavy gaussian blur (boxblur=20:20), dimmed.
         - Foreground: Main video centered, sharp, scaled to width 1080 with unsharp filter.
    """
    from smart_tracker import track_and_smooth, release_model, _compute_crop_box

    clip_duration = clip_end - clip_start
    smoothed_cx, vid_w, vid_h, quality = track_and_smooth(source, 0.0, clip_duration)

    # ── Smart Letterbox / Split Blur Layout for Graphic-Heavy News or low tracking quality ──
    if quality < 15:
        print(f"[Editor] Low active detection rate ({quality}%) — applying Smart Split Blur Layout …")
        release_model()
        _ffmpeg(
            "-i", source,
            "-filter_complex",
            (
                "[0:v]scale=1080:1920:flags=lanczos:force_original_aspect_ratio=increase,"
                "crop=1080:1920,boxblur=20:20,eq=brightness=-0.15[bg];"
                "[0:v]scale=1080:-1:flags=lanczos[fg];"
                "[bg][fg]overlay=0:(H-h)/2,unsharp=5:5:1.0:5:5:0.0[v]"
            ),
            "-map", "[v]",
            "-map", "0:a:0?",
            *get_video_codec_args(),
            "-c:a", "aac", "-b:a", "192k",
            "-threads", "2",
            out,
            desc="smart_split_layout",
        )
        return out

    # ── Anchor/Face Focus (YOLO 9:16 crop) ───────────────────────────────────
    cap    = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # hold only 1 decoded frame in RAM
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    tmp_noaudio = out.replace(".mp4", "_noaudio.mp4")
    fourcc      = cv2.VideoWriter_fourcc(*"mp4v")
    writer      = cv2.VideoWriter(tmp_noaudio, fourcc, fps, (1080, 1920))

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cx = smoothed_cx[min(frame_idx, len(smoothed_cx) - 1)]
            x1, y1, crop_w, crop_h = _compute_crop_box(cx, vid_w, vid_h)

            cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
            resized = cv2.resize(cropped, (1080, 1920), interpolation=cv2.INTER_LANCZOS4)
            writer.write(resized)
            frame_idx += 1

            del resized, cropped, frame

    finally:
        cap.release()
        writer.release()

    gc.collect()

    # Mux audio and apply unsharp boost with libx264 CRF 18
    _ffmpeg(
        "-i", tmp_noaudio,
        "-i", source,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-vf", "unsharp=5:5:1.0:5:5:0.0",
        *get_video_codec_args(),
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-max_muxing_queue_size", "4096",
        "-threads", "2",
        out,
        desc="anchor_focus_crop_mux",
    )

    try:
        os.remove(tmp_noaudio)
    except OSError:
        pass

    release_model()
    return out


def crop_to_split_screen(
    source: str,
    clip_start: float,
    clip_end: float,
    out: str,
    split_bg: Optional[str] = None,
) -> str:
    """
    Split-Screen Layout Engine with 'Burn After Use' auto-deletion:
    Places main video in top 50% (1080x960), unique background MP4 in bottom 50% (1080x960),
    and permanently deletes the background MP4 immediately after successful render to free disk space.
    """
    if not split_bg:
        split_bg = _find_random_split_video()

    if split_bg and os.path.exists(split_bg):
        print(f"[Editor] 🛡️  Split-Screen enabled — combining main video with unique background {os.path.basename(split_bg)}...")
        _ffmpeg(
            "-i", source,
            "-stream_loop", "-1", "-i", split_bg,
            "-filter_complex",
            (
                "[0:v]scale=1080:960:flags=lanczos:force_original_aspect_ratio=increase,crop=1080:960[top];"
                "[1:v]scale=1080:960:flags=lanczos:force_original_aspect_ratio=increase,crop=1080:960[bottom];"
                "[top][bottom]vstack=inputs=2[v]"
            ),
            "-map", "[v]",
            "-map", "0:a:0?",
            *get_video_codec_args(),
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-threads", "2",
            out,
            desc="split_screen",
        )

        # "Burn After Use" Storage Saver
        if os.path.exists(out) and os.path.getsize(out) > 0:
            try:
                os.remove(split_bg)
                print(f"[StorageSaver] 🗑️ Deleted used background video: {split_bg} to free up space.")
            except Exception as exc:
                print(f"[StorageSaver] ⚠️ Could not remove used background video ({split_bg}): {exc}")

    else:
        print("[Editor] 🛡️  Split-Screen enabled — no split MP4 found in split_videos/; applying dual blur split...")
        _ffmpeg(
            "-i", source,
            "-filter_complex",
            (
                "[0:v]scale=1080:960:flags=lanczos:force_original_aspect_ratio=increase,crop=1080:960[top];"
                "[0:v]scale=1080:960:flags=lanczos:force_original_aspect_ratio=increase,crop=1080:960,boxblur=25:25,eq=brightness=-0.2[bottom];"
                "[top][bottom]vstack=inputs=2[v]"
            ),
            "-map", "[v]",
            "-map", "0:a:0?",
            *get_video_codec_args(),
            "-c:a", "aac", "-b:a", "192k",
            "-threads", "2",
            out,
            desc="split_screen_fallback",
        )
    return out


# ---------------------------------------------------------------------------
# Step 3: Burn ASS subtitles
# ---------------------------------------------------------------------------

def burn_subtitles(
    source: str,
    segments: List[Dict],
    out: str,
    use_emoji: bool = True,
    subtitle_style: str = "MrBeast Dynamic",
    enable_ai_hook: bool = False,
) -> str:
    """Write an ASS file and burn it into the video with the 'ass' filter."""
    ass_path = out.replace(".mp4", ".ass")
    if subtitle_style == "MrBeast Dynamic":
        build_word_highlight_subtitles(segments, ass_path, use_emoji=use_emoji, enable_ai_hook=enable_ai_hook)
    else:
        build_ass_subtitles(segments, ass_path, use_emoji=use_emoji, enable_ai_hook=enable_ai_hook)

    # FFmpeg on Windows needs forward-slash paths and escaped colons for ass filter
    ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")

    _ffmpeg(
        "-i", source,
        "-vf", f"ass='{ass_escaped}'",
        *get_video_codec_args(),
        "-c:a", "copy",
        "-max_muxing_queue_size", "4096",
        "-threads", "2",
        out,
        desc="subtitles",
    )
    return out


# ---------------------------------------------------------------------------
# Step 4: Mix SFX
# ---------------------------------------------------------------------------

def mix_sfx(source: str, sfx_path: str, out: str, sfx_volume: float = 0.35) -> str:
    """
    Overlay a local SFX file on top of the video audio once at t=0.
    Uses FFmpeg amix with volume normalisation — no pydub needed.
    """
    _ffmpeg(
        "-i", source,
        "-i", sfx_path,
        "-filter_complex",
        (
            f"[1:a]volume={sfx_volume},apad[sfx];"
            "[0:a][sfx]amix=inputs=2:duration=first:normalize=0[aout]"
        ),
        "-map", "0:v",
        "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        out,
        desc="sfx",
    )
    return out


# ---------------------------------------------------------------------------
# Step 5: Final polish — transitions + quality boost + optional progress bar
# ---------------------------------------------------------------------------

def apply_final_polish(
    source: str,
    clip_duration: float,
    out: str,
    enable_progress_bar: bool = True,
    enable_camouflage:   bool = False,
    bar_height: int = 6,
    bar_color:  str = "0xFFFFFF",
) -> str:
    """
    Single-pass final re-encode that combines four enhancements:

    1. Fade-in  (0.2 s)  — makes every jump-cut entry feel intentional and smooth.
    2. Fade-out (0.2 s)  — makes every jump-cut exit feel intentional and smooth.
    3. Quality boost / Camouflage:
         unsharp=5:5:1.0:5:5:0.0   — luma sharpening
         eq=contrast=1.05:saturation=1.1, setpts=PTS/1.05 (if camouflage)
    4. [Optional] TikTok progress bar via drawbox (only if enable_progress_bar).
    5. [Optional] Audio 1.05x speedup + 10% BGM overlay.
    """
    d = clip_duration
    if enable_camouflage:
        d = clip_duration / 1.05

    fade_out_start = max(0.0, d - 0.22)

    vf_filters = [
        "scale=1080:1920:flags=lanczos:force_original_aspect_ratio=increase",
        "fade=t=in:st=0:d=0.2",
        f"fade=t=out:st={fade_out_start:.3f}:d=0.2",
    ]

    if enable_camouflage:
        vf_filters.insert(0, "crop=iw/1.05:ih/1.05,scale=1080:1920:flags=lanczos")
        vf_filters.append("noise=alls=1:allf=t+u")
        vf_filters.append("setpts=PTS/1.05")
        vf_filters.append("eq=contrast=1.05:saturation=1.1")
        vf_filters.append("unsharp=5:5:1.0:5:5:0.0")
    else:
        vf_filters.append("unsharp=5:5:1.0:5:5:0.0")
        vf_filters.append("eq=saturation=1.3:contrast=1.05")

    vf_filters.append(
        "drawtext=text='VizardOS AI':x=w-tw-40:y=40:fontsize=42:fontcolor=white@0.4:shadowcolor=black@0.5:shadowx=2:shadowy=2"
    )

    if enable_progress_bar:
        vf_filters.append(
            f"drawbox=x=0:y=ih-{bar_height}:w='t/{d}*iw':h={bar_height}"
            f":color={bar_color}@0.9:t=fill"
        )

    bgm_path = _find_random_bgm() if enable_camouflage else None

    if enable_camouflage:
        print("[Editor] 🛡️ Applying Extreme Anti-Copyright Filters (105% Zoom Crop, 1% Noise Grain, +1 Semitone Pitch Shift)...")
        if bgm_path and os.path.exists(bgm_path):
            print(f"[Editor] 🎶 Mixing 10% BGM from {os.path.basename(bgm_path)}...")
            _ffmpeg(
                "-i", source,
                "-stream_loop", "-1", "-i", bgm_path,
                "-filter_complex",
                (
                    f"[0:v]{','.join(vf_filters)}[v];"
                    "[0:a]asetrate=46305,atempo=1.0[a0];"
                    "[1:a]volume=0.1,apad[bgm];"
                    "[a0][bgm]amix=inputs=2:duration=first:normalize=0[a]"
                ),
                "-map", "[v]",
                "-map", "[a]",
                *get_video_codec_args(),
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-threads", "2",
                out,
                desc="final_polish_extreme_camouflage_bgm",
            )
            return out
        else:
            _ffmpeg(
                "-i", source,
                "-filter_complex",
                (
                    f"[0:v]{','.join(vf_filters)}[v];"
                    "[0:a]asetrate=46305,atempo=1.0[a]"
                ),
                "-map", "[v]",
                "-map", "[a]",
                *get_video_codec_args(),
                "-c:a", "aac", "-b:a", "192k",
                "-threads", "2",
                out,
                desc="final_polish_extreme_camouflage",
            )
            return out

    gc.collect()
    _ffmpeg(
        "-i", source,
        "-vf", ",".join(vf_filters),
        *get_video_codec_args(),
        "-c:a", "copy",
        "-max_muxing_queue_size", "4096",
        "-threads", "2",
        out,
        desc="final_polish",
    )
    return out


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def build_clip(
    source_video: str,
    clip_start: float,
    clip_end: float,
    transcript: dict,
    *,
    enable_face_crop:    bool = True,
    enable_subtitles:    bool = True,
    enable_sfx:          bool = True,
    enable_progress_bar: bool = True,
    enable_jump_cuts:    bool = True,
    use_emoji:           bool = True,
    subtitle_style:      str  = "MrBeast Dynamic",
    enable_split_screen: bool = False,
    enable_camouflage:   bool = False,
    enable_ai_hook:      bool = False,
    split_bg:            Optional[str] = None,
    output_filename:     str  = "final_clip.mp4",
) -> str:
    """
    Run the full editing pipeline sequentially.
    """
    clip_duration = clip_end - clip_start
    if clip_duration <= 0:
        print(f"[Editor] Skipping clip — zero or negative duration "
              f"({clip_start:.1f}s → {clip_end:.1f}s).")
        return None

    tmp_dir = tempfile.mkdtemp(prefix="autoclipper_")

    try:
        # --- Step 1: Cut ---------------------------------------------------
        step1 = os.path.join(tmp_dir, "s1_cut.mp4")
        print("[Editor] Step 1/6 — Cutting clip …")
        cut_clip(source_video, clip_start, clip_end, step1)
        current = step1

        effective_duration = clip_duration
        keep_segments = [(0.0, clip_duration)]

        # --- Step 1.5: Auto Jump-Cuts (silence + filler-word trim) ---------
        if enable_jump_cuts:
            print("[Editor] Step 1.5/6 — Analysing silence & filler words for jump-cuts …")
            keep_segments = jump_cutter.compute_keep_segments(transcript, clip_start, clip_end)
            if len(keep_segments) > 1:
                step1b = os.path.join(tmp_dir, "s1b_jumpcut.mp4")
                jump_cutter.apply_jump_cuts(current, keep_segments, step1b)
                current             = step1b
                effective_duration  = jump_cutter.remapped_duration(keep_segments)
                saved               = round(clip_duration - effective_duration, 1)
                print(f"[Editor]   ✂️  Trimmed {saved}s of silence/fillers "
                      f"({len(keep_segments)} segments kept) → {effective_duration:.1f}s clip.")
            else:
                print("[Editor]   Nothing worth trimming — clip already tight.")
        else:
            print("[Editor] Step 1.5/6 — Jump-cuts skipped.")

        # --- Step 2: Crop / Split Screen -----------------------------------
        if enable_split_screen:
            step2 = os.path.join(tmp_dir, "s2_split.mp4")
            print("[Editor] Step 2/6 — 🛡️  Anti-Copyright Split-Screen mode (unique gameplay bottom 50%) …")
            crop_to_split_screen(current, 0.0, effective_duration, step2, split_bg=split_bg)
            current = step2
        elif enable_face_crop:
            step2 = os.path.join(tmp_dir, "s2_crop.mp4")
            print("[Editor] Step 2/6 — YOLOv8n sports tracking → dynamic 9:16 crop …")
            crop_to_vertical(current, 0.0, effective_duration, step2)
            current = step2
        else:
            print("[Editor] Step 2/6 — YOLO crop skipped.")

        # --- Step 3: Subtitles ---------------------------------------------
        if enable_subtitles or enable_ai_hook:
            step3 = os.path.join(tmp_dir, "s3_sub.mp4")
            print(f"[Editor] Step 3/6 — Burning subtitles (AI Hook: {'ON' if enable_ai_hook else 'OFF'}) …")
            from clipper import get_clip_segments
            segs = get_clip_segments(transcript, clip_start, clip_end) if enable_subtitles else []
            if len(keep_segments) > 1 and segs:
                segs = jump_cutter.remap_segments(segs, keep_segments)
            burn_subtitles(
                current, segs, step3,
                use_emoji=use_emoji,
                subtitle_style=subtitle_style,
                enable_ai_hook=enable_ai_hook,
            )
            current = step3
        else:
            print("[Editor] Step 3/6 — Subtitles skipped.")

        # --- Step 4: SFX ---------------------------------------------------
        if enable_sfx:
            all_words = [
                w["word"]
                for seg in transcript.get("segments", [])
                for w in seg.get("words", [])
                if clip_start <= w["start"] < clip_end
            ]
            sfx_path = _find_sfx(all_words)
            if sfx_path:
                step4 = os.path.join(tmp_dir, "s4_sfx.mp4")
                print(f"[Editor] Step 4/6 — Mixing SFX ({os.path.basename(sfx_path)}) …")
                mix_sfx(current, sfx_path, step4)
                current = step4
            else:
                print("[Editor] Step 4/6 — No matching SFX found; skipped.")
        else:
            print("[Editor] Step 4/6 — SFX skipped.")

        # --- Step 5: Final polish ------------------------------------------
        step5 = os.path.join(tmp_dir, "s5_final.mp4")
        bar_label = "ON" if enable_progress_bar else "OFF"
        camo_label = "ON" if enable_camouflage else "OFF"
        print(f"[Editor] Step 5/6 — Final polish "
              f"(fade transitions + HDR boost + progress bar {bar_label} + Anti-Copyright Camouflage {camo_label}) …")
        apply_final_polish(
            current, effective_duration, step5,
            enable_progress_bar=enable_progress_bar,
            enable_camouflage=enable_camouflage,
        )
        current = step5

        # --- Copy to output dir --------------------------------------------
        final_path = os.path.join(OUTPUT_DIR, output_filename)
        shutil.copy2(current, final_path)
        print(f"[Editor] Done → {final_path}")
        return os.path.abspath(final_path)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Multi-clip orchestrator
# ---------------------------------------------------------------------------

def build_all_clips(
    source_video: str,
    clips: List[tuple],          # list of (start, end, score) from find_top_clips()
    transcript: dict,
    *,
    enable_face_crop:    bool = True,
    enable_subtitles:    bool = True,
    enable_sfx:          bool = True,
    enable_progress_bar: bool = True,
    enable_jump_cuts:    bool = True,
    use_emoji:           bool = True,
    subtitle_style:      str  = "MrBeast Dynamic",
    enable_split_screen: bool = False,
    enable_camouflage:   bool = False,
    enable_ai_hook:      bool = False,
    visual_keywords:     Optional[List[str]] = None,
    pexels_api_key:      Optional[str] = None,
    timestamp:           str  = "",
) -> List[str]:
    """
    Build one output .mp4 per clip window, sequentially.
    """
    from datetime import datetime

    if not timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_paths: List[str] = []
    used_backgrounds: List[str] = []

    for idx, clip_tuple in enumerate(clips, start=1):
        if isinstance(clip_tuple, dict):
            start = float(clip_tuple.get("start", 0.0))
            end   = float(clip_tuple.get("end", 0.0))
            score = float(clip_tuple.get("virality_score", 0.0))
        else:
            start, end = clip_tuple[0], clip_tuple[1]
            score       = clip_tuple[2] if len(clip_tuple) > 2 else 0.0

        fname       = f"clip{idx}_{timestamp}.mp4"

        print(f"\n[Editor] ══ Building Clip {idx}/{len(clips)} "
              f"({start:.1f}s→{end:.1f}s, score={score:.3f}) ══")

        vk = "relaxing nature"
        if visual_keywords and idx - 1 < len(visual_keywords) and visual_keywords[idx - 1]:
            vk = visual_keywords[idx - 1]
        elif isinstance(clip_tuple, dict) and clip_tuple.get("visual_keyword"):
            vk = clip_tuple["visual_keyword"]

        chosen_split_bg = None
        if enable_split_screen:
            chosen_split_bg = _find_random_split_video(
                used_backgrounds=used_backgrounds,
                visual_keyword=vk,
                pexels_api_key=pexels_api_key,
            )

        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    build_clip,
                    source_video        = source_video,
                    clip_start          = start,
                    clip_end            = end,
                    transcript          = transcript,
                    enable_face_crop    = enable_face_crop,
                    enable_subtitles    = enable_subtitles,
                    enable_sfx          = enable_sfx,
                    enable_progress_bar = enable_progress_bar,
                    enable_jump_cuts    = enable_jump_cuts,
                    use_emoji           = use_emoji,
                    subtitle_style      = subtitle_style,
                    enable_split_screen = enable_split_screen,
                    enable_camouflage   = enable_camouflage,
                    enable_ai_hook      = enable_ai_hook,
                    split_bg            = chosen_split_bg,
                    output_filename     = fname,
                )
                path = future.result()
            output_paths.append(path)

            # Generate SEO metadata file
            meta_name = f"clip{idx}_{timestamp}_metadata.txt"
            meta_path = os.path.join(OUTPUT_DIR, meta_name)
            title = (clip_tuple.get("titles", [""])[0] if isinstance(clip_tuple, dict) and clip_tuple.get("titles") else f"Viral Short Clip #{idx}")
            reasoning = (clip_tuple.get("reasoning", "") if isinstance(clip_tuple, dict) else "Check out this amazing clip!")
            tags = (clip_tuple.get("tags", []) if isinstance(clip_tuple, dict) else None)

            try:
                from ai_director import generate_seo_metadata_file
                generate_seo_metadata_file(
                    title=title,
                    reasoning=reasoning,
                    tags=tags,
                    virality_score=int(score if score <= 100 else score * 100),
                    out_metadata_path=meta_path,
                )
            except Exception as m_exc:
                print(f"[Editor] ⚠️ Metadata file generation skipped ({m_exc}).")

        except Exception as exc:
            print(f"[Editor] ⚠️  Clip {idx} failed: {exc}")
            output_paths.append(None)

        gc.collect()

    return output_paths
