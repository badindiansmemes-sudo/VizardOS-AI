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

# Devanagari-capable fonts — Nirmala/Mangal MUST come first so Hindi never
# renders as square boxes (Arial/DejaVu cannot draw Devanagari glyphs).
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\NirmalaB.ttf",   # Nirmala UI Bold — best pop on thumbnails
    r"C:\Windows\Fonts\Nirmala.ttf",
    r"C:\Windows\Fonts\nirmala.ttf",
    r"C:\Windows\Fonts\Mangal.ttf",
    r"C:\Windows\Fonts\mangal.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    # Last resort — bitmap default (Latin only; Hindi will show boxes)
    print("[ThumbnailGenerator] ⚠️  No Devanagari font found — install Nirmala UI or Noto Sans Devanagari.")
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
    Build a 1080x1920 thumbnail: sharpest frame from the clip + the AI
    (or template) title burned on with a dark gradient for legibility.

    Returns the absolute path to the written .jpg, or None if a usable
    frame couldn't be extracted (caller should just skip showing a
    thumbnail — never raises).
    """
    try:
        frame = _pick_best_frame(video_path, clip_start, clip_end)
        if frame is None:
            return None

        frame = _fit_and_crop(frame, THUMB_W, THUMB_H)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGB")

        # ── Dark gradient over the bottom ~40% so white text stays legible ──
        gradient = Image.new("L", (1, THUMB_H), color=0)
        for y in range(THUMB_H):
            frac = max(0.0, (y - THUMB_H * 0.55) / (THUMB_H * 0.45))
            gradient.putpixel((0, y), int(180 * min(1.0, frac)))
        gradient = gradient.resize((THUMB_W, THUMB_H))
        black_layer = Image.new("RGB", (THUMB_W, THUMB_H), (0, 0, 0))
        img = Image.composite(black_layer, img, gradient)

        draw = ImageDraw.Draw(img)

        # ── Title text, wrapped, bottom-anchored, bold accent-coloured ──────
        clean_title = (title_text or "").strip().strip('"').strip("'")
        if not clean_title:
            clean_title = "🔥 Dekho Kya Hua"
        lines = _wrap_title(clean_title, max_chars=22)[:4]

        font_size = 88 if len(lines) <= 2 else (72 if len(lines) == 3 else 62)
        font = _load_font(font_size)
        line_gap = int(font_size * 0.22)
        stroke_w = max(8, int(font_size * 0.09))

        # Measure total block height to anchor near the bottom safe-zone
        line_heights = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
            line_heights.append(bbox[3] - bbox[1])
        block_h = sum(line_heights) + line_gap * (len(lines) - 1)

        y = THUMB_H - 220 - block_h
        for line, lh in zip(lines, line_heights):
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
            line_w = bbox[2] - bbox[0]
            x = (THUMB_W - line_w) // 2
            draw.text(
                (x, y), line, font=font,
                fill="white",
                stroke_width=stroke_w,
                stroke_fill="black",
            )
            y += lh + line_gap

        # ── Small accent-coloured bar above the title (branding touch) ──────
        bar_y = max(0, y - block_h - line_gap - 40)
        draw.rectangle(
            [(THUMB_W // 2 - 60, bar_y), (THUMB_W // 2 + 60, bar_y + 10)],
            fill=accent_hex,
        )

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        img.save(out_path, "JPEG", quality=92)
        return os.path.abspath(out_path)

    except Exception as exc:
        print(f"[ThumbnailGenerator] ⚠️  Failed to build thumbnail: {exc}")
        return None
