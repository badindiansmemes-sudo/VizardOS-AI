"""
smart_tracker.py — YOLOv8n + ByteTrack dynamic person tracker for 9:16 crop.

Replaces the old OpenCV Haar Cascade face tracker entirely.

Pipeline
────────
  For every frame in [clip_start, clip_end] of the source video:
    1. Run YOLOv8n inference  (COCO class 0 = person, nano model ≈ 6 MB).
    2. Feed raw detections to ByteTrack → persistent track IDs across frames.
    3. Select the largest bounding box (= most prominent player / body in frame).
    4. Record the bounding-box centre-X.
  Then apply a centred Simple Moving Average over SMA_WINDOW frames to the
  raw centre-X list → eliminates detection jitter while following fast movement.

Return value
────────────
  (smoothed_cx_per_frame: List[int], video_width: int, video_height: int)

  The caller (video_editor.crop_to_vertical) reads the per-frame centre-X list
  to compute a per-frame crop rectangle and writes cropped frames via
  cv2.VideoWriter.  Audio is muxed back in with a single FFmpeg call.

Why OpenCV frames instead of a dynamic FFmpeg crop filter
─────────────────────────────────────────────────────────
  FFmpeg's crop filter accepts compile-time expressions, not runtime Python
  values.  Dynamic per-frame control requires writing a sendcmd file with one
  entry per frame — fragile, verbose, and version-sensitive.  Writing frames
  in Python with cv2.VideoWriter and muxing audio with one lightweight FFmpeg
  call is simpler, fully portable, and identical in output quality.

Memory / VRAM policy
────────────────────
  YOLOv8n loads once per Python session (module-level singleton).
  Call release_model() after the crop step to free GPU memory before
  the subtitle / SFX / progress-bar steps begin.
"""

import torch  # MUST be the first import — pins PyTorch's cuDNN DLLs before any
              # ctranslate2 / faster-whisper code can load a conflicting version.
import gc
import cv2
import numpy as np
from typing import List, Tuple, Optional

# ── Constants ────────────────────────────────────────────────────────────────
YOLO_WEIGHTS        = "yolov8n.pt"   # Nano model — auto-downloaded on first run
PERSON_CLASS_ID     = 0              # COCO class index for "person"
SMA_WINDOW          = 15             # Simple Moving Average window (frames)
TARGET_W            = 1080           # 9:16 output width
TARGET_H            = 1920           # 9:16 output height

# Sniper-lock parameters
LOCK_PROBE_FRAMES   = 15   # frames to observe before committing to a tracker ID
LOCK_TIMEOUT_FRAMES = 30   # consecutive frames the target can vanish before re-lock


# ── Model singleton ──────────────────────────────────────────────────────────
_yolo_model = None


def _get_model():
    """
    Load YOLOv8n on the first call and cache the instance for the session.
    Ultralytics automatically uses CUDA if available, otherwise CPU.
    """
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        print(f"[SmartTracker] Loading {YOLO_WEIGHTS} …")
        _yolo_model = YOLO(YOLO_WEIGHTS)
    return _yolo_model


# ── Maths helpers ────────────────────────────────────────────────────────────

def _sma(values: List[int], window: int) -> List[int]:
    """
    Centred Simple Moving Average.

    Each output[i] = mean of values[i-half .. i+half] (boundaries clamped).
    Output length == input length — no values are dropped.

    Args:
        values: Raw per-frame centre-X integers.
        window: Averaging window in frames.  Larger = smoother but more lag.

    Returns:
        List of smoothed integers, same length as input.
    """
    n    = len(values)
    half = window // 2
    out  = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(int(round(sum(values[lo:hi]) / (hi - lo))))
    return out


def _compute_crop_box(
    cx: int,
    vid_w: int,
    vid_h: int,
) -> Tuple[int, int, int, int]:
    """
    Given a centre-X and the video dimensions, return (x1, y1, crop_w, crop_h)
    for a 9:16 crop rectangle clamped within the frame.

    If the video is already narrower than 9:16 (portrait source), the crop
    width is clamped to vid_w and height is adjusted accordingly.
    """
    crop_h = vid_h
    crop_w = int(crop_h * 9 / 16)

    if crop_w > vid_w:          # portrait source — invert the ratio
        crop_w = vid_w
        crop_h = int(crop_w * 16 / 9)

    # Horizontal: centre on the detected player, clamp within frame
    x1 = max(0, min(cx - crop_w // 2, vid_w - crop_w))

    # Vertical: always vertically centred
    y1 = max(0, (vid_h - crop_h) // 2)

    return x1, y1, crop_w, crop_h


# ── Main public API ──────────────────────────────────────────────────────────

def track_and_smooth(
    video_path: str,
    clip_start: float,
    clip_end:   float,
) -> Tuple[List[int], int, int]:
    """
    Run YOLOv8n + ByteTrack on every frame of [clip_start, clip_end] and
    return a smoothed per-frame list of player centre-X positions.

    Tracking strategy — "sniper lock":
      Phase 1 — Probe (first LOCK_PROBE_FRAMES frames):
        Observe which ByteTrack ID appears most often as the largest detection.
        Vote for that ID on every probe frame.  Use its centre-X per frame.
      Phase 2 — Locked (remaining frames):
        ONLY follow the bounding box whose tracker_id == locked_id.
        If the target is absent, hold the last-known centre-X (no jumping).
        If the target is absent for LOCK_TIMEOUT_FRAMES consecutive frames
        (e.g. after a hard scene cut), discard the lock and restart probe.

    This eliminates the violent per-frame jumps between the player, the
    referee, and spectators that the old argmax-per-frame approach produced.

    Args:
        video_path:  Path to the video.  Typically the already-cut temp clip
                     (Step 1 output) so clip_start is usually 0.0.
        clip_start:  Start time in seconds within video_path.
        clip_end:    End time in seconds within video_path.

    Returns:
        smoothed_cx — List[int], one entry per frame.
                      Horizontally smoothed player centre-X (SMA-filtered).
        vid_w       — Original video width in pixels.
        vid_h       — Original video height in pixels.
    """
    from collections import Counter as _Counter
    import supervision as sv

    model   = _get_model()
    tracker = sv.ByteTrack()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"[SmartTracker] Cannot open: {video_path}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # hold only 1 decoded frame in RAM

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = int(clip_start * fps)
    end_frame   = int(clip_end   * fps)
    total       = max(1, end_frame - start_frame)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    raw_cx: List[int] = []
    frames_done = 0

    # ── Sniper-lock state ─────────────────────────────────────────────────────
    locked_id:              Optional[int] = None   # ByteTrack ID we follow
    probe_votes:            List[int]     = []     # candidate votes during probe
    probe_frames_done:      int           = 0      # probe frame counter
    frames_since_lock_seen: int           = 0      # consecutive absent frames

    FRAME_SKIP = 3  # Run YOLO inference every 3rd frame for ~60% speedup
    last_inference_idx: Optional[int] = None

    print(f"[SmartTracker] Tracking {total} frames "
          f"({clip_start:.1f}s → {clip_end:.1f}s, {fps:.1f} fps) | Frame-skip: 1/{FRAME_SKIP} …")
    print(f"[SmartTracker] Probe window: {LOCK_PROBE_FRAMES} frames, "
          f"re-lock timeout: {LOCK_TIMEOUT_FRAMES} frames")

    try:
        for _ in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            frames_done += 1

            is_inference_frame = (frames_done == 1) or ((frames_done - 1) % FRAME_SKIP == 0)

            if is_inference_frame:
                # ── YOLO inference — person class only ───────────────────────────
                results    = model(frame, classes=[PERSON_CLASS_ID], verbose=False)[0]
                detections = sv.Detections.from_ultralytics(results)
                del results

                # ── ByteTrack update — stable IDs across frames ───────────────────
                detections = tracker.update_with_detections(detections)

                has_det = (
                    len(detections) > 0
                    and detections.tracker_id is not None
                    and len(detections.tracker_id) > 0
                )

                # Default: hold last known position (prevents snapping to centre on miss)
                cx = raw_cx[-1] if raw_cx else vid_w // 2

                # ── Phase 1: Probe ────────────────────────────────────────────────
                if locked_id is None:
                    probe_frames_done += 1

                    if has_det:
                        boxes = detections.xyxy                       # (N, 4) float32
                        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                        best  = int(np.argmax(areas))

                        probe_votes.append(int(detections.tracker_id[best]))
                        x1, _, x2, _ = boxes[best].astype(int)
                        cx = (x1 + x2) // 2

                    if probe_frames_done >= LOCK_PROBE_FRAMES:
                        if probe_votes:
                            vote_counts = _Counter(probe_votes)
                            locked_id   = vote_counts.most_common(1)[0][0]
                            print(f"[SmartTracker] 🔒 Locked onto tracker_id={locked_id} "
                                  f"| top votes: {dict(vote_counts.most_common(3))}")
                        else:
                            print("[SmartTracker] ⚠️  Probe complete but no detections — "
                                  "extending probe …")
                        probe_frames_done = 0
                        probe_votes.clear()

                # ── Phase 2: Locked ───────────────────────────────────────────────
                else:
                    if has_det:
                        ids  = detections.tracker_id
                        mask = (ids == locked_id)

                        if np.any(mask):
                            x1, _, x2, _ = detections.xyxy[mask][0].astype(int)
                            cx = (x1 + x2) // 2
                            frames_since_lock_seen = 0
                        else:
                            frames_since_lock_seen += 1
                    else:
                        frames_since_lock_seen += 1

                    if frames_since_lock_seen >= LOCK_TIMEOUT_FRAMES:
                        print(f"[SmartTracker] 🔓 Lock on id={locked_id} lost "
                              f"({LOCK_TIMEOUT_FRAMES} absent frames) — re-probing …")
                        locked_id              = None
                        probe_frames_done      = 0
                        frames_since_lock_seen = 0
                        probe_votes.clear()

                # Linear interpolation for skipped frames between last_inference_idx and current frame
                if last_inference_idx is not None:
                    gap = len(raw_cx) - last_inference_idx
                    if gap > 1:
                        start_val = raw_cx[last_inference_idx]
                        end_val = cx
                        for k in range(1, gap):
                            interp_val = int(round(start_val + (end_val - start_val) * (k / gap)))
                            raw_cx[last_inference_idx + k] = interp_val

                raw_cx.append(cx)
                last_inference_idx = len(raw_cx) - 1
                del frame, detections
            else:
                # Skipped frame: hold last known cx (will be linearly interpolated on next inference frame)
                cx = raw_cx[-1] if raw_cx else vid_w // 2
                raw_cx.append(cx)
                del frame

            # ── Periodic VRAM flush ───────────────────────────────────────────
            # At 30 fps, every 150 frames ≈ every 5 seconds of video.
            # Keeps the CUDA allocator from accumulating fragmented blocks
            # across a long clip (e.g. 1350 frames @ 30 fps = 45 s).
            if frames_done % 150 == 0:
                torch.cuda.empty_cache()

            # Progress log every 5 seconds worth of frames
            interval = max(1, int(fps * 5))
            if frames_done % interval == 0:
                pct  = int(frames_done / total * 100)
                lock = f"id={locked_id}" if locked_id is not None else "probing"
                print(f"[SmartTracker]   … {pct}%  ({frames_done}/{total})  [{lock}]")

        # Force Python to reclaim all frame-related allocations before returning
        gc.collect()

    finally:
        # Guaranteed release even if YOLO raises mid-loop
        cap.release()

    # Pad to expected length if video ended early (last-second rounding)
    while len(raw_cx) < total:
        raw_cx.append(raw_cx[-1] if raw_cx else vid_w // 2)

    # ── Apply SMA to eliminate residual jitter ────────────────────────────────
    smoothed_cx = _sma(raw_cx, window=SMA_WINDOW)

    # Tracking quality report
    centre          = vid_w // 2
    real_detections = sum(1 for v in raw_cx if v != centre)
    quality         = int(real_detections / max(1, len(raw_cx)) * 100)
    print(f"[SmartTracker] ✅ Done — {len(smoothed_cx)} frames, "
          f"active-detection rate: {quality}%")

    return smoothed_cx, vid_w, vid_h, quality


def release_model() -> None:
    """
    Unload the YOLOv8n singleton and free GPU memory.
    Call this after the crop step is complete so subsequent pipeline steps
    (subtitles, SFX, progress bar) have full GPU headroom.
    """
    global _yolo_model
    _yolo_model = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()
    print("[SmartTracker] Model released.")
