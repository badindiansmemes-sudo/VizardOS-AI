<div align="center">
  <h1>✂️ VizardOS AI</h1>
  <p><b>The Ultimate Open-Source Shorts Generator & Video Clipper</b></p>
  
  ![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
  ![Gradio](https://img.shields.io/badge/UI-Gradio-orange?style=for-the-badge)
  ![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
  ![Free](https://img.shields.io/badge/Cost-100%25%20Free-brightgreen?style=for-the-badge)
</div>

<br>

Welcome to **VizardOS AI**! This is a 100% free, open-source alternative to expensive AI clipping tools like Opus Clip and Vizard.ai. It automatically finds the most engaging parts of long videos, adds MrBeast-style dynamic subtitles (with perfect Hindi/Devanagari support), and crops them for TikTok/Reels/Shorts using AI Face Tracking.

---

## 🚀 Key Features

* **Zero VRAM Requirement:** Cloud processing available via Groq & Hugging Face.
* **Smart AI Director:** Automatically selects clips based on "Vibes" (Comedy, Sigma, Podcast, Educational).
* **MrBeast-Style Subtitles:** Dynamic word-by-word popping subtitles with emojis.
* **Perfect Devanagari (Hindi) Support:** Built-in `Mangal` & `Nirmala UI` font rendering to prevent text breaking.
* **AI Face Tracking:** YOLOv8 integration ensures the speaker is always in the center of the frame.
* **Auto-Thumbnail Generation:** Gets you a ready-to-upload YouTube Short thumbnail with engaging clickbait titles.

---

## 🛠️ Installation (Local Setup)

Follow these simple steps to run VizardOS AI on your machine.

### Step 1: Clone the repository

```bash
git clone [https://github.com/badindiansmemes-sudo/VizardOS-AI.git](https://github.com/badindiansmemes-sudo/VizardOS-AI.git)
cd VizardOS-AI
Step 2: Install DependenciesBashpip install -r requirements.txt
Step 3: Run the AppBashpython app.py
Note: Once running, open http://localhost:7860 in your web browser.📖 Feature Guide & How to UseVizardOS AI offers three powerful transcription engines. Here is how to use them:Groq Cloud ⚡ (Fastest - Needs API Key): Blazing fast! Requires a free API key from Groq. The app auto-saves it to a .env file.Hugging Face Space ☁️ (100% Free - No Key Needed): Connects to public Hugging Face GPUs and processes your video completely for free. Best for low-end PCs.Local Whisper 🖥️ (Offline Mode): Runs entirely on your local hardware. Select small or medium from the UI.💻 System RequirementsProcessing ModeMinimum RAMProcessor (CPU)GPU / VRAM RequiredCloud (Groq/HF)4GBIntel i3 / Ryzen 3None (0GB)Local (Offline)16GBIntel i5 / Ryzen 5NVIDIA (6GB+ VRAM)
