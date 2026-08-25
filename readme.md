# VizardOS-AI 🚀

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Active](https://img.shields.io/badge/status-active--development-brightgreen.svg)]()
[![GitHub Stars](https://img.shields.io/github/stars/badindiansmemes-sudo/VizardOS-AI?style=social)](https://github.com/badindiansmemes-sudo/VizardOS-AI)

> **VizardOS-AI** is an autonomous, open-source AI video editing engine designed to transform long-form YouTube videos, podcasts, and livestreams into viral, 9:16 vertical Shorts/Reels/TikToks — complete with dynamic subtitles, YOLOv8 subject tracking, context-aware Pexels split-screens, multi-LLM story selection, and YouTube "Reused Content" Anti-Copyright camouflage.

---

## 🌟 Overview

Creating short-form content manually takes hours of tedious cutting, framing, captioning, and background mixing. **VizardOS-AI** automates the entire pipeline from raw YouTube URL or keyword search down to finished, high-converting vertical shorts.

Equipped with an **Omni-Provider Fallback Waterfall**, VizardOS-AI routes transcript analysis across frontier AI models (NVIDIA Nemotron 3, Google Gemini 3.6 Flash, Thinking Machines Inkling, Z.ai GLM 5.2, Groq, OpenRouter) so video generation never halts due to rate limits or API quotas.

---

## 📺 Live Output & Sample Preview

Below is a direct sample short produced by **VizardOS-AI** — demonstrating dynamic 9:16 vertical subject framing, context-aware Pexels vertical B-roll split-screen, MrBeast-style animated captions, and Anti-Copyright camouflage:

> 🎬 **Sample Output Video**: [`demo/sample_output.mp4`](file:///d:/vizard.ai%20%28cut%20from%20full%20videos%20into%20short%29/demo/sample_output.mp4) (Click to play / download sample video)

<p align="center">
  <a href="demo/sample_output.mp4">
    <img src="https://img.shields.io/badge/▶️_Watch_Full_Sample_Video-demo/sample_output.mp4-red?style=for-the-badge&logo=youtube" alt="Watch Sample Video"/>
  </a>
</p>

---

## 🔥 Key Features

### 🛡️ Anti-Copyright "God Mode" (Monetization Safe)
* **Cryptographic Hash Randomizer**: Applies a subtle 1% temporal/uniform noise grain filter (`noise=alls=1:allf=t+u`) over the 9:16 canvas, altering MD5/SHA256 file hashes completely.
* **Audio Pitch & Speed Shift**: Modulates audio speed (1.05x) and frequency response (+1 semitone shift via `asetrate=46305`) to pass automated Content ID matching without pitch distortion.
* **105% Zoom Crop Framing**: Scales and crops source video framing (`crop=iw/1.05:ih/1.05,scale=1080:1920`) to eliminate identical visual fingerprint matches.
* **Context-Aware Split-Screens**: Automatically fetches HD vertical B-roll from Pexels matching the emotional vibe/topic of the transcript clip (e.g., nature, urban, space, fire).

### 🤖 Omni-Provider Fallback Waterfall (Zero Downtime)
* **Tier 1 (Frontier Reasoning)**: NVIDIA Nemotron 3 Ultra/Super, Thinking Machines Inkling, Z.ai GLM 5.2, Google Gemini 3.6 Flash.
* **Tier 2 (Backup Pool)**: Groq Cloud (`whisper-large-v3`, `llama-3.3-70b`), Together AI, Cerebras, GitHub Models, Cloudflare AI, Cohere, and Local Ollama (`http://localhost:11434`).
* **Auto-Key Rotation**: Supports comma-separated multi-key pools per provider in the UI.

### 🧠 Smart Duplicate Guard & Search Bypass
* **Video ID History Engine**: Stores processed YouTube 11-character Video IDs in `processed_history.json`.
* **Keyword Auto-Search**: General search terms (e.g., `"aniruddhacharya"`) scan `ytsearch30:{query}` metadata flat, skipping previously rendered Video IDs automatically to provide infinite fresh content.

### 🎨 Next-Gen UI & Workflow Enhancements
* **Multi-Channel Profiles**: Save and load channel presets (`profiles.json`) for Vibe, Subtitle Language, and Font styling.
* **Automated SEO Metadata**: Exports `clipX_metadata.txt` alongside every output video containing YouTube Shorts titles, descriptions, reasoning scores, and trending hashtags (`#shorts #viral #trending`).
* **YOLOv8 Dynamic Subject Tracking**: Keeps speakers centered automatically in 9:16 vertical frames.
* **MrBeast Style Dynamic Captions**: High-contrast yellow/white animated word highlighting with custom emojis and local SFX overlays.

---

## ⚙️ Architecture & Fallback Flow

```
                     ┌──────────────────────────────┐
                     │   User Input (URL / Keyword) │
                     └──────────────┬───────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │  Downloader & History Engine │
                    │ (yt-dlp / Cobalt API Bypass) │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │  Whisper Speech-to-Text      │
                    │  (Groq Cloud / Local CUDA)   │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │   AI Director LLM Engine     │
                    └───────────────┬───────────────┘
                                    │
           ┌────────────────────────┴────────────────────────┐
           ▼                                                 ▼
┌──────────────────────┐                         ┌──────────────────────┐
│  Tier 1: Frontier    │                         │  Tier 2: Backup Pool │
│  • Nemotron 3 Ultra  │ ──(Rate Limit 429/404)─►│  • Groq / Together   │
│  • Gemini 3.6 Flash  │                         │  • Cerebras / Cohere │
│  • Z.ai GLM 5.2      │                         │  • Local Ollama      │
└──────────┬───────────┘                         └──────────┬───────────┘
           │                                                │
           └────────────────────────┬───────────────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │  YOLOv8 + ByteTrack Engine   │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │  FFmpeg Processing Engine    │
                    │  • 105% Zoom Crop            │
                    │  • 1% Noise Grain Hash       │
                    │  • +1 Semitone Pitch Shift   │
                    │  • Pexels Split B-Roll       │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼──────────────┐
                    │   Output: clipX.mp4 &        │
                    │   clipX_metadata.txt         │
                    └──────────────────────────────┘
```

---

## 📥 Quickstart & Installation

### Prerequisites
* **Python 3.10+** installed
* **FFmpeg** installed and added to system `PATH`
* *(Optional)* NVIDIA GPU with CUDA for local Whisper acceleration

### 1. Clone the Repository
```bash
git clone https://github.com/badindiansmemes-sudo/VizardOS-AI.git
cd VizardOS-AI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment (.env)
Create a `.env` file in the root directory or configure keys via the Gradio **Key Vault** tab:

```env
GROQ_API_KEY=gsk_your_groq_key_here
GEMINI_API_KEY=AIzaSy_your_gemini_key_here
OPENROUTER_API_KEY=sk-or-v1_your_openrouter_key_here
PEXELS_API_KEY=your_pexels_key_here
```

### 4. Launch VizardOS-AI
```bash
python app.py
```
Open your browser and navigate to `http://localhost:7860`.

---

## 🛠️ Usage Guide

1. **Select Input Mode**: Choose **📌 Manual Link** (paste a YouTube URL) or **🔍 Auto-Search** (type a keyword like `"podcast motivational"`).
2. **Choose Preset Profile**: Select **Sigma / Motivational**, **Comedy / Roast**, or **Educational / Podcast** to load tailored vibes and caption styles.
3. **Toggle Anti-Copyright Protection**: Check **Enable Audio/Color Camouflage** and **Enable Split-Screen** for complete YouTube monetization safety.
4. **Click Generate**: Watch the live status log as AI Director selects the top 5 viral clips, applies subject tracking, burns captions, and generates SEO metadata files in `output/`.

---

## 🤝 Contributing & Support

Contributions are welcome! If you find a bug, have a feature suggestion, or want to add new LLM providers/video filters:

1. Fork the Repository
2. Create a Feature Branch (`git checkout -b feature/amazing-feature`)
3. Commit your Changes (`git commit -m 'Add amazing feature'`)
4. Push to the Branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

⭐ **If you find VizardOS-AI useful, please give the repository a star on GitHub!**
