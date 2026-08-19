"""
setup.py — One-time setup script for Auto-Clipper Pro.

Downloads NLTK corpora required by RAKE-NLTK and creates the sfx/ folder
with a README so the user knows where to put sound effects.

Run once after installing requirements:
  python setup.py
"""

import os
import nltk

print("=" * 60)
print("  Auto-Clipper Pro — First-Run Setup")
print("=" * 60)

# ── NLTK data ────────────────────────────────────────────────────────────────
print("\n[1/2] Downloading NLTK stopwords & punkt tokenizer …")
nltk.download("stopwords", quiet=False)
nltk.download("punkt",     quiet=False)
nltk.download("punkt_tab", quiet=False)
print("      NLTK data OK.")

# ── SFX folder ───────────────────────────────────────────────────────────────
SFX_DIR = os.path.join(os.path.dirname(__file__), "sfx")
os.makedirs(SFX_DIR, exist_ok=True)

readme_path = os.path.join(SFX_DIR, "README.txt")
if not os.path.exists(readme_path):
    with open(readme_path, "w") as f:
        f.write(
            "Auto-Clipper Pro — SFX Folder\n"
            "==============================\n\n"
            "Place local sound-effect files here.\n"
            "The filename (without extension) must match a trigger keyword.\n\n"
            "Trigger keywords: boom, shock, explosion, surprise, fire, alert\n\n"
            "Supported formats: .mp3  .wav  .ogg  .aac\n\n"
            "Examples:\n"
            "  sfx/boom.mp3\n"
            "  sfx/shock.wav\n"
            "  sfx/surprise.ogg\n"
        )

print(f"\n[2/2] SFX folder created: {SFX_DIR}")
print("      Add .mp3/.wav files named after trigger keywords (e.g. boom.mp3).")

import os as _os
if not _os.environ.get("GROQ_API_KEY"):
    print(
        "\n⚠️  GROQ_API_KEY not found in your environment.\n"
        "   The new AI Director (story-aware clips + AI titles) will be "
        "SKIPPED until you set it — the app still runs fine on the old "
        "math-only pipeline in the meantime.\n"
        "   Windows (PowerShell):  setx GROQ_API_KEY \"your-key-here\"\n"
        "   (then restart your terminal)\n"
    )

print("\n✅ Setup complete. Run the app with:  python app.py\n")
