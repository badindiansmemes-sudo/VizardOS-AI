# ✂️ ViralCut AI - The Ultimate Open-Source Video Clipper

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Free](https://img.shields.io/badge/Cost-100%25%20Free-brightgreen)

Welcome to **ViralCut AI**! This is a 100% free, open-source alternative to expensive AI clipping tools like Opus Clip and Vizard.ai. It automatically finds the most engaging parts of long videos, adds MrBeast-style dynamic subtitles (with perfect Hindi support), and crops them for TikTok/Reels/Shorts using AI Face Tracking.

---

## 🚀 Key Features
* **Zero VRAM Requirement:** Cloud processing available via Groq & Hugging Face.
* **Smart AI Director:** Automatically selects clips based on "Vibes" (Comedy, Sigma, Podcast, Educational).
* **MrBeast-Style Subtitles:** Dynamic word-by-word popping subtitles with emojis.
* **Perfect Devanagari (Hindi) Support:** Built-in `Mangal` & `Nirmala UI` font rendering to prevent text breaking.
* **AI Face Tracking:** YOLOv8 integration ensures the speaker is always in the center of the frame.
* **Auto-Thumbnail Generation:** Gets you a ready-to-upload YouTube Short thumbnail.

---

## 🛠️ Installation (Local Setup)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/ViralCut-AI.git](https://github.com/yourusername/ViralCut-AI.git)
   cd ViralCut-AI																				Install Dependencies:

Bash
pip install -r requirements.txt
Run the App:

Bash
python app.py
Open http://localhost:7860 in your browser.

📖 Feature Guide & How to Use
ViralCut AI offers three powerful transcription engines. Here is how to use them:

1. Groq Cloud (Fastest - Needs API Key)
Best for: Lightning-fast transcription without using your PC's GPU.

Setup: Go to the UI, find the "Groq API Key" box, and enter your free key (get it from console.groq.com). The app auto-saves it to a .env file.

2. Hugging Face Space (100% Free - No Key Needed)
Best for: Users with Low-End PCs who don't want to sign up for API keys.

Setup: Just select "HF Space Cloud" from the Whisper Model dropdown. It anonymously connects to public Hugging Face GPUs and processes your video for free.

3. Local Whisper (Offline Mode)
Best for: Users with good GPUs (NVIDIA 6GB+ VRAM) and complete privacy.

Setup: Select small (Local) or medium (Local). It runs entirely on your hardware.

🎭 Content Vibe Selector
Choose the mood of your output before generating:

🚀 General Viral: Standard engaging clips.

🗿 Sigma / Motivational: High-impact, deep message moments.

😂 Comedy / Roast: Funny, high-energy interactions.

🧠 Educational / Podcast: Informative and knowledge-dense parts.

💻 System Requirements
Cloud Mode (Groq / HF): Any basic laptop (i3/Ryzen 3), 4GB RAM, No GPU required.

Local Mode: 16GB RAM, Intel i5/Ryzen 5, NVIDIA GPU with 6GB+ VRAM.

❤️ Credits & Contribution
Built with ❤️ for the open-source community. If you like this project, please consider giving it a ⭐ on GitHub!