"""
thumbnail_generator.py — Auto-generates a ready-to-upload thumbnail (.jpg)
per clip: picks the sharpest/most-vivid candidate frame from the clip
window, then burns the AI-generated hook title on top with a readable
gradient backdrop. This is the same "thumbnail comes free with the clip"
behaviour Vizard.ai/Opus Clip ship.

Zero external API — pure OpenCV (frame sampling / sharpness) + Pillow
(text overlay). Never blocks the pipeline: any failure returns None and
the caller just skips displaying a thumbnail for that clip.
"""

import os
import textwrap
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

THUMB_W, THUMB_H = 1080, 1920   # matches the 9:16 vertical output
_CANDIDATE_SAMPLES = 6          # frames scanned per clip to pick the best one

def _load_font(size: int = 80):
    try:
        return ImageFont.truetype("C:\\Windows\\Fonts\\nirmalab.ttf", size=size) # Nirmala Bold
    except Exception:
        try:
            return ImageFont.truetype("C:\\Windows\\Fonts\\nirmala.ttf", size=size)
        except Exception:
            return ImageFont.load_default()


def _sharpness(frame: np.ndarray) -> float:
    """Variance of the Laplacian — a standard, cheap focus/detail metric."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _pick_best_frame(video_path: str, clip_start: float, clip_end: float) -> Optional[np.ndarray]:
    """Sample a handful of frames across the clip and return the sharpest one
    (avoids picking a motion-blurred frame as the thumbnail)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    duration = clip_end - clip_start
    if duration <= 0:
        cap.release()
        return None

    best_frame, best_score = None, -1.0
    for i in range(_CANDIDATE_SAMPLES):
        # Skip the very first/last 10% — those are usually mid-word/mid-fade.
        t = clip_start + duration * (0.12 + 0.76 * i / max(1, _CANDIDATE_SAMPLES - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ret, frame = cap.read()
        if not ret:
            continue
        score = _sharpness(frame)
        if score > best_score:
            best_score, best_frame = score, frame

    cap.release()
    return best_frame


def _fit_and_crop(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize+centre-crop a frame to exactly target_w x target_h (9:16)."""
    h, w = frame.shape[:2]
    target_ratio = target_w / target_h
    src_ratio    = w / h

    if src_ratio > target_ratio:
        # source is wider than target -> crop width
        new_w = int(h * target_ratio)
        x0    = (w - new_w) // 2
        frame = frame[:, x0 : x0 + new_w]
    else:
        # source is taller/narrower -> crop height
        new_h = int(w / target_ratio)
        y0    = (h - new_h) // 2
        frame = frame[y0 : y0 + new_h, :]

    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)


def _wrap_title(title: str, max_chars: int = 22) -> List[str]:
    """Word-wrap for longer Shorts titles (10-15 words + hashtags)."""
    return textwrap.wrap(title, width=max_chars, break_long_words=False) or [title]


def generate_thumbnail(
    video_path: str,
    clip_start: float,
    clip_end: float,
    title_text: str,
    out_path: str,
    accent_hex: str = "#FFD60A",
) -> Optional[str]:
    """
    Build a 1080x1920 (9:16 vertical) high-CTR thumbnail: sharpest frame from clip,
    semi-transparent black vignette overlay, vertically & horizontally centered title,
    bold Nirmala font, black drop-shadow + thick stroke.
    """
    try:
        frame = _pick_best_frame(video_path, clip_start, clip_end)
        if frame is None:
            return None

        # 1. Strictly resize/crop to 1080x1920 (9:16 vertical ratio)
        frame = _fit_and_crop(frame, THUMB_W, THUMB_H)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")

        # 2. Semi-transparent black overlay (opacity 120/255) for high-contrast vignette
        overlay = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 120))
        img = Image.alpha_composite(img, overlay).convert("RGB")

        draw = ImageDraw.Draw(img)

        # 3. Smart text wrapping so long 10-word Hindi titles don't go off-screen
        clean_title = (title_text or "").strip().strip('"').strip("'")
        if not clean_title:
            clean_title = "🔥 Dekho Kya Hua"
        lines = _wrap_title(clean_title, max_chars=18)[:4]

        # 4. Pro text styling using nirmalab.ttf (Bold) with dynamic font sizing
        font_size = 80 if len(lines) <= 2 else (68 if len(lines) == 3 else 56)
        font = _load_font(font_size)
        line_gap = int(font_size * 0.25)

        # Measure total block height for vertical centering
        line_heights = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=6)
            line_heights.append(bbox[3] - bbox[1])
        block_h = sum(line_heights) + line_gap * (len(lines) - 1)

        # Vertically center the text block
        y = (THUMB_H - block_h) // 2

        # 5. Render drop shadow (x+5, y+5) in Black, then main text in bright Yellow (#FFD700) with stroke_width=6
        for line, lh in zip(lines, line_heights):
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=6)
            line_w = bbox[2] - bbox[0]
            x = (THUMB_W - line_w) // 2

            # Black drop shadow (offset +5, +5)
            draw.text(
                (x + 5, y + 5), line, font=font,
                fill="black",
                stroke_width=6,
                stroke_fill="black",
            )
            # Main text (bright Yellow with thick black stroke)
            draw.text(
                (x, y), line, font=font,
                fill="#FFD700",
                stroke_width=6,
                stroke_fill="black",
            )
            y += lh + line_gap

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        img.save(out_path, "JPEG", quality=95)
        return os.path.abspath(out_path)

    except Exception as exc:
        print(f"[ThumbnailGenerator] ⚠️  Failed to build thumbnail: {exc}")
        return None
