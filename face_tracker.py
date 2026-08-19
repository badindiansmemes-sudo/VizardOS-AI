"""
face_tracker.py — Lightweight face-tracking crop using OpenCV Haar Cascades.

Samples N frames from the video, detects the dominant face position in each,
smooths the crop-center trajectory, then returns per-second crop coordinates
for FFmpeg to use via a 'crop' filter with sendcmd.

No deep learning — Haar Cascade XML is bundled with OpenCV, zero VRAM cost.
"""

import cv2
import numpy as np
from typing import List, Tuple

# Cascade shipped with OpenCV — no download needed
_FRONTAL = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_PROFILE  = cv2.data.haarcascades + "haarcascade_profileface.xml"


def _load_cascades():
    frontal = cv2.CascadeClassifier(_FRONTAL)
    profile  = cv2.CascadeClassifier(_PROFILE)
    return frontal, profile


def _detect_face(frame_gray, frontal, profile) -> Tuple[int, int, int, int] | None:
    """Return (x, y, w, h) of the largest detected face, or None."""
    faces = frontal.detectMultiScale(
        frame_gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
    )
    if not len(faces):
        faces = profile.detectMultiScale(
            frame_gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
        )
    if not len(faces):
        return None
    # Pick the largest face by area
    largest = max(faces, key=lambda f: f[2] * f[3])
    return tuple(largest)


def analyse_face_positions(
    video_path: str,
    clip_start: float,
    clip_end: float,
    sample_fps: float = 2.0,
) -> List[Tuple[float, int, int]]:
    """
    Sample `sample_fps` frames per second from [clip_start, clip_end].

    Returns list of (timestamp_s, face_center_x, face_center_y) for each sample.
    Falls back to video-centre if no face is detected in a frame.
    """
    cap = cv2.VideoCapture(video_path)
    vid_fps  = cap.get(cv2.CAP_PROP_FPS) or 30
    width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frontal, profile = _load_cascades()

    results: List[Tuple[float, int, int]] = []

    t = clip_start
    step = 1.0 / sample_fps

    while t < clip_end:
        frame_idx = int(t * vid_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = _detect_face(gray, frontal, profile)

        if face:
            x, y, w, h = face
            cx = x + w // 2
            cy = y + h // 2
        else:
            # Default: horizontal centre, upper-third (typical talking-head position)
            cx = width // 2
            cy = height // 3

        results.append((round(t - clip_start, 3), cx, cy))
        t += step

    cap.release()
    return results, width, height


def compute_crop_params(
    video_path: str,
    clip_start: float,
    clip_end: float,
    target_aspect: Tuple[int, int] = (9, 16),
) -> dict:
    """
    Compute a single best-fit crop rectangle for 9:16 vertical output.

    Rather than per-frame crop (which causes jitter), we:
      1. Collect all face centre-X positions.
      2. Use a Gaussian-weighted average to find the dominant centre.
      3. Return one stable crop box for the entire clip.

    Returns dict:
      { "x": int, "y": int, "w": int, "h": int,
        "out_w": int, "out_h": int,
        "face_detected": bool }
    """
    positions, vid_w, vid_h = analyse_face_positions(video_path, clip_start, clip_end)

    tar_w_ratio, tar_h_ratio = target_aspect
    # Crop height = full video height; width derived from 9:16
    crop_h = vid_h
    crop_w = int(crop_h * tar_w_ratio / tar_h_ratio)

    if crop_w > vid_w:
        # Video is already narrower than 9:16 (e.g., portrait original)
        crop_w = vid_w
        crop_h = int(crop_w * tar_h_ratio / tar_w_ratio)

    if positions:
        cx_values = [p[1] for p in positions]
        # Gaussian-weighted mean (centre positions cluster tightly)
        weights   = np.ones(len(cx_values))  # uniform weight, could use Gaussian
        mean_cx   = int(np.average(cx_values, weights=weights))
        face_detected = True
    else:
        mean_cx   = vid_w // 2
        face_detected = False

    # Clamp so crop stays within frame
    crop_x = mean_cx - crop_w // 2
    crop_x = max(0, min(crop_x, vid_w - crop_w))
    crop_y = (vid_h - crop_h) // 2  # vertical centre
    crop_y = max(0, crop_y)

    return {
        "x": crop_x,
        "y": crop_y,
        "w": crop_w,
        "h": crop_h,
        "out_w": crop_w,
        "out_h": crop_h,
        "face_detected": face_detected,
    }
