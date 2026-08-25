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

import os
import urllib.request
import textwrap
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

THUMB_W, THUMB_H = 1080, 1920   # matches the 9:16 vertical output
_CANDIDATE_SAMPLES = 6          # frames scanned per clip to pick the best one

import ssl

FONT_NOTO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "NotoSansDevanagari-Bold.ttf")
NOTO_DEV_URL = "https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/NotoSansDevanagari/NotoSansDevanagari-Bold.ttf"


def _ensure_noto_font() -> Optional[str]:
    """Download NotoSansDevanagari-Bold.ttf if not present locally."""
    if os.path.exists(FONT_NOTO_PATH):
        return FONT_NOTO_PATH
    try:
        print("[ThumbnailGenerator] 📥 Downloading NotoSansDevanagari-Bold.ttf for Hindi font support...")
        ssl_ctx = ssl._create_unverified_context()
        req = urllib.request.Request(
            NOTO_DEV_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, context=ssl_ctx) as resp, open(FONT_NOTO_PATH, "wb") as out_f:
            out_f.write(resp.read())
        print("[ThumbnailGenerator] ✅ NotoSansDevanagari-Bold.ttf downloaded successfully!")
        return FONT_NOTO_PATH
    except Exception as exc:
        print(f"[ThumbnailGenerator] ⚠️ Could not download NotoSansDevanagari font: {exc}")
        return None


def _load_font(size: int = 100):
    """
    Robust Devanagari/Hindi font loading mechanism using absolute Windows paths:
    1. Windows system Hindi fonts (Nirmala UI / Mangal)
    2. Auto-downloaded NotoSansDevanagari-Bold.ttf
    3. Default PIL fallback
    """
    win_fonts = [
        r"C:\Windows\Fonts\nirmalab.ttf",
        r"C:\Windows\Fonts\nirmala.ttf",
        r"C:\Windows\Fonts\mangalb.ttf",
        r"C:\Windows\Fonts\mangal.ttf",
    ]
    for font_path in win_fonts:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue

    noto_path = _ensure_noto_font()
    if noto_path and os.path.exists(noto_path):
        try:
            return ImageFont.truetype(noto_path, size=size)
        except Exception:
            pass

    return ImageFont.load_default()


def _sharpness(frame: np.ndarray) -> float:
    """Variance of the Laplacian — a standard focus metric."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _pick_best_frame(video_path: str, clip_start: float, clip_end: float) -> Optional[np.ndarray]:
    """Sample candidate frames across the clip and return the sharpest one."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    duration = clip_end - clip_start
    if duration <= 0:
        cap.release()
        return None

    best_frame, best_score = None, -1.0
    for i in range(_CANDIDATE_SAMPLES):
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
        new_w = int(h * target_ratio)
        x0    = (w - new_w) // 2
        frame = frame[:, x0 : x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0    = (h - new_h) // 2
        frame = frame[y0 : y0 + new_h, :]

    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)


def _wrap_title(title: str, max_chars: int = 13) -> List[str]:
    """Word-wrap for YouTube Shorts thumbnail text."""
    return textwrap.wrap(title, width=max_chars, break_long_words=False) or [title]


def generate_thumbnail(
    video_path: str,
    clip_start: float,
    clip_end: float,
    title_text: str,
    out_path: str,
    accent_hex: str = "#FFD700",
) -> Optional[str]:
    """
    Build a 1080x1920 (9:16 vertical) high-CTR YouTube Shorts thumbnail:
    - Upper third placement (y = 15% image height) to keep speaker faces clear.
    - Massively large text (5.5% image height = ~105px font).
    - Pure white fill with thick sharp 6px black stroke (no dark box).
    """
    try:
        frame = _pick_best_frame(video_path, clip_start, clip_end)
        if frame is None:
            return None

        # 1. Resize/crop to 1080x1920 (9:16 vertical ratio)
        frame = _fit_and_crop(frame, THUMB_W, THUMB_H)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGB")

        draw = ImageDraw.Draw(img)

        # 2. Clean and wrap Hindi title (max 13 chars per line)
        clean_title = (title_text or "").strip().strip('"').strip("'")
        if not clean_title:
            clean_title = "Dekho Kya Hua"
        lines = _wrap_title(clean_title, max_chars=13)[:3]

        # 3. Dynamic Font Size: ~5.5% of THUMB_H (e.g. ~105px for 1920h)
        base_font_size = int(THUMB_H * 0.055)
        if len(lines) > 2:
            base_font_size = int(THUMB_H * 0.048)

        font = _load_font(base_font_size)
        stroke_width = max(5, int(THUMB_W * 0.006))  # 6px stroke for 1080w

        # Measure lines to ensure max line width stays within 80% of THUMB_W
        max_allowed_w = int(THUMB_W * 0.80)
        line_widths = []
        line_heights = []

        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
            lw = bbox[2] - bbox[0]
            lh = bbox[3] - bbox[1]
            line_widths.append(lw)
            line_heights.append(lh)

        # Scale down slightly if any line exceeds 80% canvas width
        max_lw = max(line_widths) if line_widths else max_allowed_w
        if max_lw > max_allowed_w:
            scale_factor = max_allowed_w / max_lw
            base_font_size = int(base_font_size * scale_factor)
            font = _load_font(base_font_size)
            line_widths, line_heights = [], []
            for line in lines:
                bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
                line_widths.append(bbox[2] - bbox[0])
                line_heights.append(bbox[3] - bbox[1])

        line_gap = int(base_font_size * 0.25)

        # 4. Position text at absolute bottom 15% (85% down canvas, leaving center faces fully visible)
        start_y = int(THUMB_H * 0.85)

        # 5. Render HD Pure White Text with thick black stroke (NO dark box)
        y_cursor = start_y
        for line, lw, lh in zip(lines, line_widths, line_heights):
            x = (THUMB_W - lw) // 2

            draw.text(
                (x, y_cursor),
                line,
                font=font,
                fill="white",
                stroke_width=stroke_width,
                stroke_fill="black",
            )
            y_cursor += lh + line_gap

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        img.save(out_path, "JPEG", quality=95)
        return os.path.abspath(out_path)

    except Exception as exc:
        print(f"[ThumbnailGenerator] ⚠️  Failed to build thumbnail: {exc}")
        return None
