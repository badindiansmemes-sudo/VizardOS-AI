"""
env_bootstrap.py — Redirects EVERY cache / model-download directory this
project touches onto the project's own drive, so nothing silently fills up
the C: system drive.

Without this, only yt-dlp's temp/merge files were redirected (via
downloader.py's tempfile.tempdir override). Everything else — the
faster-whisper/Hugging Face model cache, PyTorch's cache, Ultralytics'
config dir, and NLTK's stopwords/punkt data — has its OWN default cache
path baked in by that library, and every single one of those defaults to
somewhere under C:\\Users\\<you>\\... regardless of where the project
folder lives.

CRITICAL: this must be the FIRST import in app.py (and setup.py), before
transcriber / smart_tracker / nltk / anything that touches these libraries
— they read these environment variables once, the first time they're
imported, and ignore changes made afterwards.
"""

import os
import tempfile

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_ROOT  = os.path.join(_PROJECT_DIR, "cache")

_REDIRECTS = {
    # faster-whisper / Hugging Face Hub model downloads (the big one —
    # Whisper "base"/"small" models are several hundred MB each)
    "HF_HOME":                os.path.join(_CACHE_ROOT, "huggingface"),
    "HUGGINGFACE_HUB_CACHE":  os.path.join(_CACHE_ROOT, "huggingface", "hub"),
    "TRANSFORMERS_CACHE":     os.path.join(_CACHE_ROOT, "huggingface", "transformers"),
    # PyTorch's own cache (separate from HF's)
    "TORCH_HOME":             os.path.join(_CACHE_ROOT, "torch"),
    # Ultralytics (YOLOv8) settings/config dir
    "YOLO_CONFIG_DIR":        os.path.join(_CACHE_ROOT, "ultralytics"),
    # NLTK stopwords/punkt data (small, but still C: by default)
    "NLTK_DATA":              os.path.join(_CACHE_ROOT, "nltk_data"),
    # Windows system temp — anything using tempfile / %TEMP% / %TMP%
    "TMP":                    os.path.join(_PROJECT_DIR, "temp"),
    "TEMP":                   os.path.join(_PROJECT_DIR, "temp"),
}

for _env_key, _path in _REDIRECTS.items():
    os.makedirs(_path, exist_ok=True)
    os.environ[_env_key] = _path

# Also patch Python's tempfile module directly (belt-and-braces — some
# libraries call tempfile.gettempdir() instead of reading %TEMP%).
tempfile.tempdir = _REDIRECTS["TMP"]


# ---------------------------------------------------------------------------
# Windows CUDA DLL auto-discovery
# ---------------------------------------------------------------------------
# faster-whisper (via CTranslate2) needs cublas64_12.dll at runtime, and
# THAT DLL has its own dependency chain (nvJitLink, cusparse, etc.) shipped
# across SEVERAL separate "nvidia-*-cu12" pip packages. Rather than guess
# which sub-packages are installed by name (cublas, cudnn, cuda_nvrtc, ...
# there are a dozen of these and the exact set needed keeps changing), we
# find the single shared "nvidia" namespace package folder and walk its
# ENTIRE tree once, registering every folder that contains a .dll — this
# automatically covers whichever nvidia-*-cu12 packages happen to be
# installed, including ones we didn't think to name explicitly.
def _register_nvidia_dll_dirs() -> None:
    if os.name != "nt":
        return

    import importlib.util

    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError, ModuleNotFoundError):
        spec = None

    registered = set()
    if spec is not None and spec.submodule_search_locations:
        for base_dir in spec.submodule_search_locations:
            for root, _dirs, files in os.walk(base_dir):
                if any(f.lower().endswith(".dll") for f in files):
                    registered.add(root)

    # CTranslate2 / LoadLibrary on Windows often resolves transitive CUDA
    # deps via PATH, not only via os.add_dll_directory(). Keep both.
    path_entries = [
        p for p in os.environ.get("PATH", "").split(os.pathsep) if p
    ]
    path_set = {os.path.normcase(os.path.abspath(p)) for p in path_entries}

    for d in registered:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
        abs_d = os.path.abspath(d)
        key = os.path.normcase(abs_d)
        if key not in path_set:
            path_entries.append(abs_d)
            path_set.add(key)

    if registered:
        os.environ["PATH"] = os.pathsep.join(path_entries)

    # Verify the critical cublas DLL is physically present (the usual
    # missing piece when GPU transcription fails on Windows).
    cublas_found = any(
        os.path.isfile(os.path.join(d, "cublas64_12.dll"))
        for d in registered
    )

    if registered:
        print(f"[EnvBootstrap] ✅ Registered {len(registered)} NVIDIA DLL "
              f"director{'y' if len(registered) == 1 else 'ies'} for GPU transcription:")
        for d in sorted(registered):
            print(f"[EnvBootstrap]     {d}")
        if cublas_found:
            print("[EnvBootstrap] ✅ Found cublas64_12.dll — CUDA math libs look ready.")
        else:
            print(
                "[EnvBootstrap] ⚠️  WARNING: cublas64_12.dll was NOT found in any "
                "registered NVIDIA DLL directory.\n"
                "   GPU transcription will fail until the cuBLAS package is installed.\n"
                "   Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 "
                "nvidia-cuda-runtime-cu12"
            )
    else:
        print(
            "[EnvBootstrap] ℹ️  No nvidia-*-cu12 DLLs found via pip packages — "
            "GPU transcription will fall back to CPU unless a system CUDA "
            "install already provides these on PATH.\n"
            "   Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 "
            "nvidia-cuda-runtime-cu12"
        )


_register_nvidia_dll_dirs()

print(f"[EnvBootstrap] ✅ All model/cache downloads redirected under: {_CACHE_ROOT}")
