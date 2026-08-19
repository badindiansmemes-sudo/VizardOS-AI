<div align="center">
  <h1>✂️ VizardOS AI</h1>
  <p><b>The Ultimate Open-Source Shorts Generator & Video Clipper</b></p>
  
  ![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
  ![Gradio](https://img.shields.io/badge/UI-Gradio-orange?style=for-the-badge)
  ![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
  ![Free](https://img.shields.io/badge/Cost-100%25%20Free-brightgreen?style=for-the-badge)
</div>

---

Welcome to **VizardOS AI**! This is a 100% free, open-source alternative to expensive AI clipping tools like Opus Clip and Vizard.ai. It automatically finds the most engaging parts of long videos, adds MrBeast-style dynamic subtitles (with perfect Hindi/Devanagari support), and crops them for TikTok/Reels/Shorts using AI Face Tracking.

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

**1. Clone the repository:**
```bash
git clone https://github.com/badindiansmemes-sudo/VizardOS-AI.git
cd VizardOS-AI
2. Install Dependencies:Bashpip install -r requirements.txt
3. Run the App:Bashpython app.py
Once running, open http://localhost:7860 in your web browser.📖 Feature Guide & How to UseVizardOS AI offers three powerful transcription engines. Here is how to use them:1. Groq Cloud ⚡ (Fastest - Needs API Key)Best for: Lightning-fast transcription without using your PC's GPU.Setup: Go to the UI, find the "Groq API Key" box, and enter your free key (get it from console.groq.com). The app auto-saves it to a .env file.2. Hugging Face Space ☁️ (100% Free - No Key Needed)Best for: Users with Low-End PCs who don't want to sign up for API keys.Setup: Just select "HF Space Cloud" from the Whisper Model dropdown. It anonymously connects to public Hugging Face GPUs and processes your video for free.3. Local Whisper 🖥️ (Offline Mode)Best for: Users with good GPUs and complete privacy.Setup: Select small (Local) or medium (Local). It runs entirely on your local hardware.💻 System RequirementsModeRAMProcessorGPU / VRAMCloud (Groq/HF)4GB+i3 / Ryzen 3 (Basic)Not Required (0GB)Local (Offline)16GB+i5 / Ryzen 5 (Good)NVIDIA (6GB+ 
