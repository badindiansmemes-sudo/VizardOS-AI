"""
downloader.py — Downloads video from YouTube/Reels using yt-dlp.
Saves to a local 'downloads' folder and returns (file_path, video_title).

Features
────────
  • Direct URL   — any yt-dlp compatible link (YouTube, Instagram Reels, etc.)
  • Search term  — a plain-text query; find_fresh_search_target() fetches the
                   top 15 results metadata-only, skips already-processed IDs,
                   and returns the URL of the first fresh video.
  • Duplicate guard — processed_history.json tracks every video that has been
                   successfully clipped.  fetch_video_info() + is_duplicate()
                   let app.py abort the pipeline before downloading.
"""

import os
import json
import tempfile
import yt_dlp
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Redirect ALL temporary files to the D: drive project folder so that
# yt-dlp merge/mux operations never fill the C: system drive.
# ---------------------------------------------------------------------------
_LOCAL_TEMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(_LOCAL_TEMP, exist_ok=True)
tempfile.tempdir = _LOCAL_TEMP

DOWNLOAD_DIR = os.path.join(os.path.dirname(__file__), "downloads")
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "processed_history.json")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------

def load_history() -> dict:
    """
    Load processed_history.json and return it as a dict keyed by video ID.

    Schema:
        {
          "<video_id>": {
            "title":        "Video title string",
            "processed_at": "2026-06-13 14:30:00"
          },
          ...
        }

    Returns {} if the file is missing or corrupted (never raises).
    """
    if not os.path.exists(HISTORY_FILE):
        return {}
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def record_processed(video_id: str, title: str) -> None:
    """
    Append a successfully processed video to processed_history.json.
    Safe to call even if the file doesn't exist yet — it will be created.

    Args:
        video_id: YouTube video ID (11-char string from yt-dlp info["id"]).
        title:    Human-readable video title.
    """
    history = load_history()
    history[video_id] = {
        "title":        title,
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[History] Saved: {video_id!r} → {title!r}")


# ---------------------------------------------------------------------------
# Smart Auto-Search with history bypass
# ---------------------------------------------------------------------------

_SEARCH_POOL = 30   # candidates to scan before declaring all exhausted


def find_fresh_search_target(query: str) -> tuple[str, str, str]:
    """
    Fetch the top _SEARCH_POOL YouTube results for `query` (metadata only),
    loop through them, skip any whose ID is already in processed_history.json,
    and return the first fresh one.

    Args:
        query: Free-text search term (no "ytsearch" prefix needed).

    Returns:
        (watch_url, video_id, title)
          watch_url — direct youtube.com/watch?v=... URL ready for download.
          video_id  — YouTube's 11-char ID (exact, no string parsing needed).
          title     — human-readable video title.

    Raises:
        RuntimeError("ALL_PROCESSED") if all _SEARCH_POOL candidates are known.
        RuntimeError(msg)             for any yt-dlp extraction failure.
    """
    target = f"ytsearch{_SEARCH_POOL}:{query}"

    ydl_opts = {
        "quiet":        True,
        "no_warnings":  True,
        "noplaylist":   False,  # keep the playlist wrapper so we get all entries
        "extract_flat": True,   # metadata only — no per-video network round-trips
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(target, download=False)

    entries = info.get("entries") or []
    if not entries:
        raise RuntimeError(f"yt-dlp returned no results for query: {query!r}")

    history = load_history()
    print(f"[Downloader] Scanning {len(entries)} results for a fresh video …")

    for entry in entries:
        vid_id    = entry.get("id", "")
        vid_title = entry.get("title", "Unknown Title")

        if vid_id in history:
            print(f"[Downloader] Skipping duplicate: {vid_title!r} (id={vid_id!r})")
            continue

        # Fresh video — build canonical URL from the real ID (never parse URLs)
        watch_url = f"https://www.youtube.com/watch?v={vid_id}"
        print(f"[Downloader] ✅ Fresh target: {vid_title!r} (id={vid_id!r})")
        return watch_url, vid_id, vid_title

    raise RuntimeError("ALL_PROCESSED")


# ---------------------------------------------------------------------------
# Metadata peek (no download)
# ---------------------------------------------------------------------------

def fetch_video_info(url_or_query: str) -> tuple[str, str]:
    """
    Resolve a URL or search query to a YouTube video ID and title WITHOUT
    downloading any video bytes.  Used by app.py for the duplicate guard.

    Args:
        url_or_query: YouTube URL or free-text search query.

    Returns:
        (video_id, title)
          video_id — YouTube's 11-character video identifier (e.g. "dQw4w9WgXcQ").
          title    — Human-readable video title.

    Raises:
        RuntimeError if yt-dlp cannot resolve the target.
    """
    target = _resolve_target(url_or_query)

    ydl_opts = {
        "quiet":       True,
        "no_warnings": True,
        "noplaylist":  True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(target, download=False)

    actual      = _unwrap_entry(info)
    video_id    = actual.get("id", "unknown")
    video_title = actual.get("title", "Unknown Title")
    print(f"[Downloader] Peeked: id={video_id!r}  title={video_title!r}")
    return video_id, video_title


# ---------------------------------------------------------------------------
# Main download
# ---------------------------------------------------------------------------

def download_video(url_or_query: str, progress_callback=None) -> tuple[str, str]:
    """
    Download a video and return (local_path, video_title).

    Accepts either:
      • A direct URL  (starts with "http") — downloaded as-is.
      • A search term (anything else)      — passed to yt-dlp as
        "ytsearch1:<query>" which searches YouTube and downloads the top result.

    Args:
        url_or_query:      YouTube URL, Instagram URL, or free-text search query.
        progress_callback: Optional callable(percent: float, speed: str).

    Returns:
        (abs_path, video_title)
    """
    target = _resolve_target(url_or_query)

    output_template = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")

    def _hook(d: dict):
        if progress_callback and d.get("status") == "downloading":
            downloaded = d.get("downloaded_bytes", 0)
            total      = d.get("total_bytes") or d.get("total_bytes_estimate", 1)
            percent    = (downloaded / total) * 100 if total else 0
            speed      = d.get("_speed_str", "N/A")
            progress_callback(percent, speed)

    def _base_opts(player_client: str) -> dict:
        return {
            "format":              "bestvideo[height<=1080][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "outtmpl":             output_template,
            "merge_output_format": "mp4",
            "quiet":               True,
            "no_warnings":         True,
            "progress_hooks":      [_hook],
            "geo_bypass":          True,
            "noplaylist":          True,
            # ── 403 Forbidden mitigation ─────────────────────────────────────
            # YouTube's default "web" player client frequently hands out
            # googlevideo URLs that expire/throttle mid-download and come
            # back as a 403. Forcing the "android" client (and falling back
            # to "ios"/"web" if that also fails) avoids this almost entirely.
            "extractor_args": {"youtube": {"player_client": [player_client]}},
            "http_chunk_size": 10 * 1024 * 1024,   # 10 MB chunks — re-requests
                                                    # a fresh URL more often,
                                                    # so a stale link can't
                                                    # 403 the whole download.
            "retries":          10,
            "fragment_retries": 10,
        }

    # Try android first (most reliable against 403 as of 2026), then ios,
    # then the default web client as a last resort.
    last_error: Optional[Exception] = None
    actual = None
    for client in ("android", "ios", "web"):
        ydl_opts = _base_opts(client)
        try:
            print(f"[Downloader] Attempting download with player_client={client!r} …")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(target, download=True)
            actual = _unwrap_entry(info)
            break
        except Exception as exc:
            last_error = exc
            print(f"[Downloader] ⚠️  player_client={client!r} failed: {exc} — trying next client …")
            continue

    if actual is None:
        raise RuntimeError(
            f"Download failed on all player clients (android/ios/web). "
            f"Last error: {last_error}"
        )

    video_title = actual.get("title", "Unknown Title")

    # Resolve the filename yt-dlp chose (any of the opts dicts work here —
    # outtmpl/merge_output_format are identical across clients)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        filename = ydl.prepare_filename(actual)

    # yt-dlp may merge into .mp4 regardless of template extension
    if not os.path.exists(filename):
        base, _ = os.path.splitext(filename)
        for ext in (".mp4", ".mkv", ".webm"):
            candidate = base + ext
            if os.path.exists(candidate):
                filename = candidate
                break

    return os.path.abspath(filename), video_title


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _resolve_target(url_or_query: str) -> str:
    """Return the yt-dlp target string: URL as-is, or ytsearch1:<query>.
    Only used by fetch_video_info() and download_video() for direct/URL paths.
    Auto-Search keyword paths go through find_fresh_search_target() instead."""
    s = url_or_query.strip()
    return s if s.startswith("http") else f"ytsearch1:{s}"


def _unwrap_entry(info: dict) -> dict:
    """Unwrap a ytsearch1: playlist result to its single video entry."""
    if info.get("_type") == "playlist" and info.get("entries"):
        return info["entries"][0]
    return info
