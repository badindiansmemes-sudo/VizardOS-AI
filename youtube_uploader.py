"""
youtube_uploader.py — Automated YouTube Shorts uploader via YouTube Data API v3.

OAuth 2.0 Web / Local Flow:
  • Reads client secrets from `client_secrets.json` (Google Cloud Console OAuth 2.0 Desktop credentials).
  • Persists authenticated credentials to `token.pickle` for automatic re-use.
  • Performs token refresh automatically when expired.

Public API:
  connect_account() -> str
  is_authenticated() -> bool
  upload_to_youtube(video_path, title, description=None, tags=None, publish_at=None, privacy_status="public") -> dict
"""

import os
import pickle
from datetime import datetime
from typing import List, Optional, Dict
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# OAuth 2.0 Scope for uploading YouTube videos
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]

CLIENT_SECRETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "client_secrets.json")
TOKEN_PICKLE_FILE   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "token.pickle")


def is_authenticated() -> bool:
    """Check if valid or refreshable token.pickle exists."""
    if not os.path.exists(TOKEN_PICKLE_FILE):
        return False
    try:
        with open(TOKEN_PICKLE_FILE, "rb") as f:
            creds = pickle.load(f)
            return creds and (creds.valid or creds.refresh_token)
    except Exception:
        return False


def get_authenticated_service():
    """
    Authenticate against YouTube Data API v3.
    Loads cached OAuth credentials from token.pickle if available, refreshes if
    expired, or opens browser consent flow via InstalledAppFlow on first run.
    """
    credentials = None

    if os.path.exists(TOKEN_PICKLE_FILE):
        try:
            with open(TOKEN_PICKLE_FILE, "rb") as token_file:
                credentials = pickle.load(token_file)
        except Exception as exc:
            print(f"[YouTube Uploader] ⚠️ Failed to load cached token: {exc}")
            credentials = None

    if not credentials or not credentials.valid:
        if credentials and credentials.expired and credentials.refresh_token:
            print("[YouTube Uploader] Refreshing expired OAuth credentials...")
            credentials.refresh(Request())
        else:
            if not os.path.exists(CLIENT_SECRETS_FILE):
                raise FileNotFoundError(
                    f"Cannot find '{os.path.basename(CLIENT_SECRETS_FILE)}'. "
                    "Please download your OAuth 2.0 Client Credentials JSON from Google Cloud Console "
                    "and save it as 'client_secrets.json' in the project root."
                )
            print("[YouTube Uploader] Initiating browser OAuth 2.0 flow...")
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRETS_FILE, SCOPES)
            credentials = flow.run_local_server(port=0)

        with open(TOKEN_PICKLE_FILE, "wb") as token_file:
            pickle.dump(credentials, token_file)
            print(f"[YouTube Uploader] Saved OAuth credentials to {TOKEN_PICKLE_FILE}")

    return build("youtube", "v3", credentials=credentials)


def connect_account() -> str:
    """
    Trigger OAuth login flow via browser and return status string.
    """
    try:
        service = get_authenticated_service()
        # Fetch channel snippet to confirm user account
        channels = service.channels().list(mine=True, part="snippet").execute()
        items = channels.get("items", [])
        if items:
            channel_name = items[0]["snippet"]["title"]
            return f"✅ Account Connected: {channel_name} (Session saved to token.pickle)"
        return "✅ YouTube Account Successfully Connected!"
    except Exception as exc:
        return f"❌ Connection Failed: {exc}"


def upload_to_youtube(
    video_path: str,
    title: str,
    description: Optional[str] = None,
    tags: Optional[List[str]] = None,
    publish_at: Optional[str] = None,
    privacy_status: str = "public",
) -> Optional[Dict]:
    """
    Upload a vertical video to YouTube Shorts using YouTube Data API v3.

    Args:
        video_path: Path to the local .mp4 video file.
        title: Video title (automatically appends #shorts if missing).
        description: Video description text (automatically appends #shorts if missing).
        tags: List of tag strings / SEO keywords.
        publish_at: ISO 8601 datetime string (e.g. '2026-08-20T15:00:00Z').
                    If provided, privacyStatus will be set to 'private' and publishAt set.
        privacy_status: 'public', 'unlisted', or 'private'.

    Returns:
        API response dict containing video ID and upload metadata, or raises error.
    """
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Ensure #shorts hashtag is present in both title and description
    clean_title = (title or "").strip()
    if "#shorts" not in clean_title.lower():
        clean_title = f"{clean_title} #shorts"

    desc_text = (description or "").strip()
    if "#shorts" not in desc_text.lower():
        desc_text = f"{desc_text}\n\n#shorts #viral #trending" if desc_text else "#shorts #viral #trending"

    tag_list = list(tags) if tags else []
    if "shorts" not in [t.lower() for t in tag_list]:
        tag_list.append("shorts")

    # Determine status & scheduling
    status_body = {
        "selfDeclaredMadeForKids": False,
    }

    if publish_at and publish_at.strip():
        iso_str = publish_at.strip()
        status_body["privacyStatus"] = "private"
        status_body["publishAt"] = iso_str
        print(f"[YouTube Uploader] Scheduled upload set: privacy=private, publishAt={iso_str}")
    else:
        status_body["privacyStatus"] = privacy_status

    youtube = get_authenticated_service()

    body = {
        "snippet": {
            "title": clean_title,
            "description": desc_text,
            "tags": tag_list,
            "categoryId": "24",  # Entertainment
        },
        "status": status_body,
    }

    print(f"[YouTube Uploader] Uploading stream for: {os.path.basename(video_path)!r}")
    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"[YouTube Uploader] Progress: {int(status.progress() * 100)}%")

    video_id = response.get("id")
    print(f"[YouTube Uploader] ✅ Upload complete! Video ID: {video_id}")
    return response


# Alias for backward compatibility
upload_short = upload_to_youtube


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_video = sys.argv[1]
        upload_to_youtube(test_video, "Test Short Title", privacy_status="private")
    else:
        print("Usage: python youtube_uploader.py <path_to_video.mp4>")
