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
import subprocess
import tempfile
import shutil
import concurrent.futures
import cv2
from typing import List, Dict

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
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SFX_DIR,    exist_ok=True)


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
    if _NVENC_CACHE is not None:
        return _NVENC_CACHE

    if FORCE_NVENC:
        print("[VideoEditor] 🚀 FORCE_NVENC is True — NVIDIA NVENC GPU Acceleration Forced!")
        _NVENC_CACHE = True
        return True

    try:
        proc = subprocess.run(
            ["ffmpeg", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if "h264_nvenc" not in proc.stdout:
            _NVENC_CACHE = False
            return False

        # Run a 1-frame nullsrc test to confirm GPU driver & NVENC initialization
        test_proc = subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "nullsrc=s=64x64:d=0.1",
                "-c:v", "h264_nvenc",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        _NVENC_CACHE = (test_proc.returncode == 0)
    except Exception as exc:
        print(f"[VideoEditor] NVENC detection check failed ({exc}) — falling back to libx264.")
        _NVENC_CACHE = False

    if _NVENC_CACHE:
        print("[VideoEditor] 🚀 NVIDIA NVENC GPU hardware acceleration detected & enabled!")
    else:
        print("[VideoEditor] ⚙️  Using CPU video encoder (libx264).")

    return _NVENC_CACHE


def get_video_codec_args() -> list[str]:
    """
    Dynamically select GPU (h264_nvenc) or CPU (libx264) codec parameters.
    """
    if is_nvenc_available():
        return [
            "-c:v", "h264_nvenc",
            "-preset", "p6",
            "-b:v", "12M",
            "-maxrate", "16M",
            "-bufsize", "16M",
            "-pix_fmt", "yuv420p",
        ]
    else:
        return [
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-maxrate", "12M",
            "-bufsize", "16M",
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
                "[bg][fg]overlay=0:(H-h)/2,unsharp=5:5:0.8:5:5:0.0[v]"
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
        "-vf", "unsharp=5:5:0.8:5:5:0.0",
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


# ---------------------------------------------------------------------------
# Step 3: Burn ASS subtitles
# ---------------------------------------------------------------------------

def burn_subtitles(
    source: str,
    segments: List[Dict],
    out: str,
    use_emoji: bool = True,
    subtitle_style: str = "MrBeast Dynamic",
) -> str:
    """Write an ASS file and burn it into the video with the 'ass' filter."""
    ass_path = out.replace(".mp4", ".ass")
    if subtitle_style == "MrBeast Dynamic":
        build_word_highlight_subtitles(segments, ass_path, use_emoji=use_emoji)
    else:
        build_ass_subtitles(segments, ass_path, use_emoji=use_emoji)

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
    bar_height: int = 6,
    bar_color:  str = "0xFFFFFF",
) -> str:
    """
    Single-pass final re-encode that combines four enhancements:

    1. Fade-in  (0.2 s)  — makes every jump-cut entry feel intentional and smooth.
    2. Fade-out (0.2 s)  — makes every jump-cut exit feel intentional and smooth.
    3. Quality boost:
         unsharp=5:5:0.8:5:5:0.0   — luma sharpening (5×5 kernel, amount 0.8)
         eq=saturation=1.3:contrast=1.05 — mild HDR-style colour pop.
    4. [Optional] TikTok progress bar via drawbox (only if enable_progress_bar).

    Uses NVENC if available, falling back to libx264.
    """
    d = clip_duration
    fade_out_start = max(0.0, d - 0.22)

    vf_filters = [
        "scale=1080:1920:flags=lanczos:force_original_aspect_ratio=increase",
        "fade=t=in:st=0:d=0.2",
        f"fade=t=out:st={fade_out_start:.3f}:d=0.2",
        "unsharp=5:5:0.8:5:5:0.0",
        "eq=saturation=1.3:contrast=1.05",
        "drawtext=text='VizardOS AI':x=w-tw-40:y=40:fontsize=42:fontcolor=white@0.4:shadowcolor=black@0.5:shadowx=2:shadowy=2",
    ]

    if enable_progress_bar:
        vf_filters.append(
            f"drawbox=x=0:y=ih-{bar_height}:w='t/{d}*iw':h={bar_height}"
            f":color={bar_color}@0.9:t=fill"
        )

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
    output_filename:     str  = "final_clip.mp4",
) -> str:
    """
    Run the full editing pipeline sequentially.

    Args:
        source_video:  Path to the downloaded video.
        clip_start:    Clip start time (seconds) in source video.
        clip_end:      Clip end time (seconds) in source video.
        transcript:    Full transcript dict from transcriber (for segments/keywords).
        enable_*:      Feature toggles.
        output_filename: Name of the final output file.

    Returns:
        Absolute path to the final rendered clip, or None if clip_duration <= 0.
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

        # Effective duration + a subtitle-timeline remap function.
        # Both start as pure passthroughs and are overwritten if jump-cuts run.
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

        # --- Step 2: Crop --------------------------------------------------
        if enable_face_crop:
            step2 = os.path.join(tmp_dir, "s2_crop.mp4")
            print("[Editor] Step 2/6 — YOLOv8n sports tracking → dynamic 9:16 crop …")
            # `current` may already be jump-cut (starts at 0, effective_duration long) —
            # track across its own full length either way.
            crop_to_vertical(current, 0.0, effective_duration, step2)
            current = step2
        else:
            print("[Editor] Step 2/6 — YOLO crop skipped.")

        # --- Step 3: Subtitles ---------------------------------------------
        if enable_subtitles:
            step3 = os.path.join(tmp_dir, "s3_sub.mp4")
            print("[Editor] Step 3/6 — Burning subtitles …")
            from clipper import get_clip_segments
            segs = get_clip_segments(transcript, clip_start, clip_end)
            if len(keep_segments) > 1:
                segs = jump_cutter.remap_segments(segs, keep_segments)
            burn_subtitles(
                current, segs, step3,
                use_emoji=use_emoji,
                subtitle_style=subtitle_style,
            )
            current = step3
        else:
            print("[Editor] Step 3/6 — Subtitles skipped.")

        # --- Step 4: SFX ---------------------------------------------------
        if enable_sfx:
            # Collect all words in the clip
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

        # --- Step 5: Final polish (always runs) --------------------------------
        step5 = os.path.join(tmp_dir, "s5_final.mp4")
        bar_label = "ON" if enable_progress_bar else "OFF"
        print(f"[Editor] Step 5/6 — Final polish "
              f"(fade transitions + HDR quality boost + progress bar {bar_label}) …")
        # Use effective_duration (post jump-cut) so fade-out/progress-bar timing
        # matches the ACTUAL rendered length, not the pre-trim window.
        apply_final_polish(
            current, effective_duration, step5,
            enable_progress_bar=enable_progress_bar,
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
    timestamp:           str  = "",
) -> List[str]:
    """
    Build one output .mp4 per clip window, sequentially (never in parallel)
    to avoid memory spikes.

    Args:
        source_video: Path to the downloaded source video.
        clips:        List of (start_sec, end_sec, score) tuples — e.g. from
                      clipper.find_top_clips().  Processed in list order
                      (already sorted best-first by find_top_clips).
        transcript:   Full transcript dict (for subtitles & SFX keywords).
        enable_*:     Feature toggles passed straight to build_clip().
        timestamp:    Optional timestamp string for unique filenames.
                      Auto-generated from datetime if empty.

    Returns:
        List of absolute paths to the rendered clips (same length as `clips`,
        or shorter if some clips fail — errors are printed but not raised so
        the UI can still show the successful ones).
    """
    from datetime import datetime

    if not timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_paths: List[str] = []

    for idx, clip_tuple in enumerate(clips, start=1):
        start, end = clip_tuple[0], clip_tuple[1]
        score       = clip_tuple[2] if len(clip_tuple) > 2 else 0.0
        fname       = f"clip{idx}_{timestamp}.mp4"

        print(f"\n[Editor] ══ Building Clip {idx}/{len(clips)} "
              f"({start:.1f}s→{end:.1f}s, score={score:.3f}) ══")

        # Each clip runs in a dedicated child process (max_workers=1 = one at a
        # time).  When the child exits, the OS reclaims ALL C++ heap memory —
        # OpenCV frame buffers, FFmpeg mux queues, YOLO tensors — with
        # mathematical certainty.  This prevents cumulative RAM growth across
        # the 5-clip sequential pipeline that causes WinError 1455.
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
                    output_filename     = fname,
                )
                path = future.result()   # blocks until child exits cleanly
            output_paths.append(path)
        except Exception as exc:
            print(f"[Editor] ⚠️  Clip {idx} failed: {exc}")
            output_paths.append(None)   # keep list length aligned with input

        # Reclaim anything the parent process accumulated while waiting
        gc.collect()

    return output_paths
