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
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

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
    Guards against query strings — only records real YouTube video IDs.
    """
    if not video_id or video_id in ("search_target", "direct_input", "unknown") or len(video_id) > 20:
        return
    history = load_history()
    history[video_id] = {
        "title":        title,
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"[History] Saved video_id={video_id!r} → {title!r}")


# ---------------------------------------------------------------------------
# Smart Auto-Search with history bypass
# ---------------------------------------------------------------------------

_SEARCH_POOL = 30   # candidates to scan before declaring all exhausted
_BROWSER_FALLBACK_ORDER = [
    ("chrome",),
    ("edge",),
    ("firefox",),
    ("brave",),
    ("opera",),
    ("vivaldi",),
]


def download_via_cobalt_api(youtube_url: str, output_path: Optional[str] = None) -> tuple[str, str]:
    """
    Seamless Third-Party Server Bypass via Cobalt API:
    Sends a POST request to Cobalt API (api.cobalt.tools) with payload {"url": youtube_url}.
    Parses the JSON response for the direct unblocked MP4 download link and downloads it using urllib.request.urlretrieve.
    """
    print("[Downloader] yt-dlp blocked. Seamlessly bypassing via server API...")
    import urllib.request
    import ssl
    import json
    import time

    if not output_path:
        out_name = f"cobalt_video_{int(time.time())}.mp4"
        output_path = os.path.abspath(os.path.join(DOWNLOAD_DIR, out_name))

    cobalt_endpoints = [
        "https://api.cobalt.tools/api/json",
        "https://api.cobalt.tools/",
        "https://cobalt.api.kwiatek.xyz/api/json",
        "https://cobalt.tools/api/json",
    ]

    ssl_ctx = ssl._create_unverified_context()
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }
    payload_data = json.dumps({"url": youtube_url}).encode("utf-8")

    direct_mp4_url = None
    title = "Downloaded Video (Cobalt Server Bypass)"

    for ep in cobalt_endpoints:
        try:
            req = urllib.request.Request(ep, data=payload_data, headers=headers, method="POST")
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=15.0) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
                if isinstance(res_data, dict):
                    direct_mp4_url = res_data.get("url") or res_data.get("picker", [{}])[0].get("url")
                    if res_data.get("filename"):
                        title = res_data["filename"]
                if direct_mp4_url:
                    print(f"[Downloader] ✅ Cobalt API resolved direct stream URL from endpoint: {ep}")
                    break
        except Exception as exc:
            print(f"[Downloader] ⚠️ Cobalt API endpoint ({ep}) attempt failed: {exc}")
            continue

    if not direct_mp4_url:
        raise RuntimeError("Cobalt API server bypass could not resolve a direct download link.")

    print(f"[Downloader] 📥 Downloading MP4 directly from server bypass link...")
    dl_req = urllib.request.Request(direct_mp4_url, headers={"User-Agent": headers["User-Agent"]})
    with urllib.request.urlopen(dl_req, context=ssl_ctx, timeout=120.0) as resp, open(output_path, "wb") as out_f:
        out_f.write(resp.read())

    print(f"[Downloader] ✅ Downloaded via Cobalt API: {output_path}")
    return output_path, title


def _get_working_browser_cookies() -> Optional[tuple[str, ...]]:
    """
    Finds a working browser cookie specification on Windows.
    Tries Chrome first, then Edge, Firefox, Brave, Opera, Vivaldi.
    """
    for browser in _BROWSER_FALLBACK_ORDER:
        try:
            opts = {"cookiesfrombrowser": browser, "quiet": True, "no_warnings": True}
            with yt_dlp.YoutubeDL(opts):
                pass
            return browser
        except Exception as exc:
            continue
    return None


def _extract_info_with_cookie_fallback(target: str, base_opts: dict, download: bool = False) -> tuple[dict, dict]:
    """
    Execute yt_dlp extract_info without forcing mandatory cookie errors:
    Tries primary fast attempt (No cookies) first, then browser cookies if present.
    """
    browsers = [None] + list(_BROWSER_FALLBACK_ORDER)
    last_exc = None

    for browser in browsers:
        opts = dict(base_opts)
        if browser:
            opts["cookiesfrombrowser"] = browser

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target, download=download)
            return info, opts
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(f"yt-dlp extraction failed for target {target!r}: {last_exc}")


def find_fresh_search_target(query: str) -> tuple[str, str, str]:
    """
    Fetch the top _SEARCH_POOL YouTube results for `query` (metadata only),
    loop through them, skip any whose ID is already in processed_history.json,
    and return the first fresh one.
    """
    target = f"ytsearch{_SEARCH_POOL}:{query}"

    base_opts = {
        "quiet":        True,
        "no_warnings":  True,
        "noplaylist":   False,
        "extract_flat": True,
    }

    try:
        info, _ = _extract_info_with_cookie_fallback(target, base_opts, download=False)
    except Exception as exc:
        print(f"[Downloader] yt-dlp metadata search failed: {exc}")
        # Build search target fallback
        fake_url = f"https://www.youtube.com/results?search_query={query}"
        return fake_url, "search_target", query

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
    downloading any video bytes.
    """
    target = _resolve_target(url_or_query)

    base_opts = {
        "quiet":       True,
        "no_warnings": True,
        "noplaylist":  True,
    }

    try:
        info, _ = _extract_info_with_cookie_fallback(target, base_opts, download=False)
        actual      = _unwrap_entry(info)
        video_id    = actual.get("id", "unknown")
        video_title = actual.get("title", "Unknown Title")
        print(f"[Downloader] Peeked: id={video_id!r}  title={video_title!r}")
        return video_id, video_title
    except Exception as exc:
        print(f"[Downloader] fetch_video_info yt-dlp peek failed ({exc}) — generating fallback ID...")
        if "watch?v=" in target:
            vid = target.split("watch?v=")[-1].split("&")[0]
            return vid, "YouTube Video"
        return "direct_input", url_or_query


# ---------------------------------------------------------------------------
# Main download
# ---------------------------------------------------------------------------

def download_video(url_or_query: str, progress_callback=None) -> tuple[str, str]:
    """
    Download a video and return (local_path, video_title).
    Primary fast attempt via yt-dlp (no cookies prompt forced).
    If yt-dlp fails with bot/cookie error, silently catches it and uses download_via_cobalt_api.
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
            "format":              "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "outtmpl":             output_template,
            "merge_output_format": "mp4",
            "quiet":               True,
            "no_warnings":         True,
            "progress_hooks":      [_hook],
            "geo_bypass":          True,
            "noplaylist":          True,
            "extractor_args":      {"youtube": {"player_client": [player_client]}},
            "http_chunk_size":     10 * 1024 * 1024,
            "retries":             5,
            "fragment_retries":    5,
        }

    last_error: Optional[Exception] = None
    actual = None
    final_opts = None

    for client in ("android", "ios", "web"):
        b_opts = _base_opts(client)
        try:
            print(f"[Downloader] Attempting fast download with player_client={client!r} …")
            info, used_opts = _extract_info_with_cookie_fallback(target, b_opts, download=True)
            actual = _unwrap_entry(info)
            final_opts = used_opts
            break
        except Exception as exc:
            last_error = exc
            print(f"[Downloader] ⚠️ yt-dlp player_client={client!r} attempt failed: {exc}")
            continue

    if actual is not None:
        video_title = actual.get("title", "Unknown Title")
        with yt_dlp.YoutubeDL(final_opts or _base_opts("web")) as ydl:
            filename = ydl.prepare_filename(actual)

        if not os.path.exists(filename):
            base, _ = os.path.splitext(filename)
            for ext in (".mp4", ".mkv", ".webm"):
                candidate = base + ext
                if os.path.exists(candidate):
                    filename = candidate
                    break
        return os.path.abspath(filename), video_title

    # --- Fallback: Cobalt Third-Party Server Bypass ---
    print(f"[Downloader] ⚠️ yt-dlp download failed on all clients ({last_error}). Triggering Cobalt API fallback...")
    raw_url = target
    if not raw_url.startswith("http"):
        raw_url = f"https://www.youtube.com/results?search_query={url_or_query}"

    try:
        return download_via_cobalt_api(raw_url)
    except Exception as cobalt_exc:
        raise RuntimeError(
            f"All download attempts failed (yt-dlp: {last_error} | Cobalt API: {cobalt_exc}). "
            f"Please check your internet connection or URL."
        )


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
