"""
Youtubewright.py — Playwright-based YouTube Shorts Browser Automation Engine.

Bypasses official YouTube Data API quota limits by driving a persistent
Chromium browser session.

Features:
  1. login_youtube(): Opens a visible browser, lets user log into studio.youtube.com once,
     and saves session cookies/local storage in ./youtube_session.
  2. upload_short(): Uses the saved session to automate uploading Shorts with custom titles,
     descriptions, and optional scheduled dates/times.
"""

import os
import time
from typing import Optional, Dict
from playwright.sync_api import sync_playwright

SESSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "youtube_session")


def login_youtube() -> str:
    """
    Launch a visible Chromium browser with persistent context.
    Navigates to studio.youtube.com and waits for the user to log in manually.
    Once the studio dashboard loads, saves the session and closes.
    """
    os.makedirs(SESSION_DIR, exist_ok=True)
    print(f"[Playwright] Launching browser for YouTube login... Session dir: {SESSION_DIR}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(
                user_data_dir=SESSION_DIR,
                headless=False,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--start-maximized",
                ],
                viewport=None,
            )
            page = browser.pages[0] if browser.pages else browser.new_page()
            print("[Playwright] Navigating to https://studio.youtube.com ...")
            page.goto("https://studio.youtube.com", wait_until="domcontentloaded")

            print("[Playwright] ⏳ Please log into your Google/YouTube account in the opened browser window.")
            print("[Playwright] Waiting for Studio Dashboard to load...")

            # Wait for YouTube Studio main dashboard indicators
            try:
                page.wait_for_selector("#avatar-btn, #create-icon, #upload-icon, #channel-header", timeout=300000)
                page.wait_for_timeout(3000)
                print("[Playwright] ✅ Login successful! Dashboard detected.")
                browser.close()
                return "✅ YouTube Account Session Saved Successfully! You can now use Auto-Upload."
            except Exception as exc:
                browser.close()
                return f"⚠️ Login timeout or window closed before dashboard loaded: {exc}"

    except Exception as exc:
        return f"❌ Playwright launch error: {exc}"


def upload_short(
    video_path: str,
    title: str,
    description: Optional[str] = None,
    schedule_date: Optional[str] = None,
    schedule_time: Optional[str] = None,
) -> Dict[str, str]:
    """
    Automate uploading a Short to studio.youtube.com using saved session.

    Args:
        video_path: Path to local .mp4 video file.
        title: Short title (auto-appends #shorts if missing).
        description: Description text (auto-appends #shorts if missing).
        schedule_date: Date string (YYYY-MM-DD) or None for instant publish.
        schedule_time: Time string (HH:MM) or None for instant publish.

    Returns:
        Dict with status and logs/message.
    """
    if not os.path.exists(SESSION_DIR):
        return {"status": "error", "message": "❌ No saved YouTube session found. Please run Step 1 (Login) first!"}

    if not video_path or not os.path.exists(video_path):
        return {"status": "error", "message": f"❌ Video file not found: {video_path}"}

    # Format Title and Description with #shorts
    clean_title = (title or "").strip()
    if "#shorts" not in clean_title.lower():
        clean_title = f"{clean_title} #shorts"

    desc_text = (description or "").strip()
    if "#shorts" not in desc_text.lower():
        desc_text = f"{desc_text}\n\n#shorts #viral #trending" if desc_text else "#shorts #viral #trending"

    print(f"[Playwright] Starting YouTube Shorts upload process...")
    print(f"[Playwright] Video: {video_path!r}")
    print(f"[Playwright] Title: {clean_title!r}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(
                user_data_dir=SESSION_DIR,
                headless=False,  # Headful helps bypass Google bot checks reliably
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                ],
            )
            page = browser.pages[0] if browser.pages else browser.new_page()
            print("[Playwright] Navigating to studio.youtube.com...")
            page.goto("https://studio.youtube.com", wait_until="domcontentloaded")
            page.wait_for_timeout(4000)

            # Check if user is logged in
            if "signin" in page.url or "accounts.google.com" in page.url:
                browser.close()
                return {"status": "error", "message": "❌ Session expired or not logged in. Please click 'Step 1: Login to YouTube' again."}

            # 1. Click 'Create' button
            print("[Playwright] Clicking 'Create' button...")
            create_btn = page.locator("#create-icon, button[aria-label='Create'], ytcp-button:has-text('Create')").first
            create_btn.wait_for(state="visible", timeout=30000)
            create_btn.click()
            page.wait_for_timeout(1500)

            # 2. Click 'Upload videos'
            print("[Playwright] Selecting 'Upload videos'...")
            upload_menu_item = page.locator("#text-item-0, ytcp-text-menu-item:has-text('Upload videos'), tp-yt-paper-item:has-text('Upload videos')").first
            upload_menu_item.click()
            page.wait_for_timeout(2000)

            # 3. Set input files
            print("[Playwright] Selecting video file...")
            file_input = page.locator("input[type='file']").first
            file_input.set_input_files(video_path)
            page.wait_for_timeout(5000)

            # 4. Fill Title and Description
            print("[Playwright] Filling metadata (Title & Description)...")
            page.wait_for_selector("div[id='textbox'][contenteditable='true'], #title-textarea", timeout=60000)
            page.wait_for_timeout(2000)

            title_box = page.locator("ytcp-social-suggestions-textbox[outer-title-type='TITLE'] #textbox, #title-textarea #textbox, div[id='textbox']").first
            title_box.click()
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            title_box.type(clean_title, delay=25)
            page.wait_for_timeout(1000)

            desc_box = page.locator("ytcp-social-suggestions-textbox[outer-title-type='DESCRIPTION'] #textbox, #description-textarea #textbox").first
            if desc_box.is_visible():
                desc_box.click()
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
                desc_box.type(desc_text, delay=15)
                page.wait_for_timeout(1000)

            # 5. Click Next buttons (Details -> Video Elements -> Checks -> Visibility)
            print("[Playwright] Navigating through wizard steps...")
            for step_num in range(3):
                page.wait_for_timeout(2500)
                next_btn = page.locator("#next-button, button:has-text('Next'), ytcp-button[id='next-button']").first
                if next_btn.is_visible() and next_btn.is_enabled():
                    next_btn.click()
                    page.wait_for_timeout(2000)

            # 6. Visibility or Scheduling
            page.wait_for_timeout(2500)
            is_scheduled = bool(schedule_date and schedule_date.strip())

            if is_scheduled:
                print(f"[Playwright] Scheduling upload for Date: {schedule_date}, Time: {schedule_time}...")
                # Click Schedule radio button/accordion
                schedule_radio = page.locator("#schedule-radio-button, tp-yt-paper-radio-button[name='SCHEDULE'], ytcp-video-visibility-select-schedule, #schedule-toggle").first
                if schedule_radio.is_visible():
                    schedule_radio.click()
                    page.wait_for_timeout(2000)

                # Try date input fill if available
                date_box = page.locator("#datepicker-trigger input, ytcp-date-picker input").first
                if date_box.is_visible():
                    date_box.click()
                    page.keyboard.press("Control+A")
                    page.keyboard.press("Backspace")
                    date_box.type(schedule_date.strip(), delay=30)
                    page.keyboard.press("Enter")
                    page.wait_for_timeout(1000)

                time_box = page.locator("#time-of-day-trigger input, ytcp-time-of-day-picker input").first
                if schedule_time and time_box.is_visible():
                    time_box.click()
                    page.keyboard.press("Control+A")
                    page.keyboard.press("Backspace")
                    time_box.type(schedule_time.strip(), delay=30)
                    page.keyboard.press("Enter")
                    page.wait_for_timeout(1000)

                # Click Schedule button
                print("[Playwright] Submitting Schedule...")
                done_btn = page.locator("#done-button, ytcp-button[id='done-button'], button:has-text('Schedule')").first
                done_btn.click()
                page.wait_for_timeout(5000)

                browser.close()
                return {"status": "success", "message": f"✅ Short Successfully Scheduled for {schedule_date} {schedule_time or ''}!"}

            else:
                print("[Playwright] Setting Visibility to Public...")
                public_radio = page.locator("tp-yt-paper-radio-button[name='PUBLIC'], #first-container tp-yt-paper-radio-button, #public-radio-button").first
                if public_radio.is_visible():
                    public_radio.click()
                    page.wait_for_timeout(1500)

                print("[Playwright] Publishing Short...")
                done_btn = page.locator("#done-button, ytcp-button[id='done-button'], button:has-text('Publish')").first
                done_btn.click()
                page.wait_for_timeout(6000)

                browser.close()
                return {"status": "success", "message": "🚀 Short Successfully Published to YouTube!"}

    except Exception as exc:
        print(f"[Playwright] ❌ Automation error: {exc}")
        return {"status": "error", "message": f"❌ Browser Automation Error: {exc}"}


if __name__ == "__main__":
    import sys
    print("Testing Youtubewright.py...")
    if len(sys.argv) > 1 and sys.argv[1] == "--login":
        print(login_youtube())
    else:
        print("Run with --login to test browser session login.")
