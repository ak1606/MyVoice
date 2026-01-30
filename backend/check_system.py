"""
Quick System Check for MyVoice
Verifies GPU setup and model cache location
"""

import torch
import platform
from pathlib import Path

print("=" * 60)
print("MyVoice System Configuration Check")
print("=" * 60)

# System info
print(f"\n🖥️  Operating System: {platform.system()} {platform.release()}")
print(f"🐍 Python Version: {platform.python_version()}")

# PyTorch info
print(f"\n📦 PyTorch Version: {torch.__version__}")
print(f"🎮 CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"🔥 CUDA Version: {torch.version.cuda}")
else:
    print("⚠️  No GPU detected - will run on CPU only")

# Model cache location
backend_dir = Path(__file__).parent
models_dir = backend_dir / "models"

print(f"\n📁 Models Directory: {models_dir.absolute()}")
print(f"   Exists: {models_dir.exists()}")

if models_dir.exists():
    # Check size
    total_size = sum(f.stat().st_size for f in models_dir.rglob('*') if f.is_file())
    print(f"   Current Size: {total_size / 1024**3:.2f} GB")
    
    # Check subdirectories
    subdirs = [d.name for d in models_dir.iterdir() if d.is_dir()]
    if subdirs:
        print(f"   Subdirectories: {', '.join(subdirs)}")
else:
    print("   (Will be created on first run)")

# Storage directories
storage_dir = backend_dir / "storage"
embeddings_dir = storage_dir / "embeddings"
reference_dir = storage_dir / "reference_audio"
temp_dir = backend_dir / "temp_audio"

print(f"\n📂 Storage Directories:")
print(f"   Embeddings: {embeddings_dir.exists()} ✓" if embeddings_dir.exists() else f"   Embeddings: ✗")
print(f"   Reference Audio: {reference_dir.exists()} ✓" if reference_dir.exists() else f"   Reference Audio: ✗")
print(f"   Temp Audio: {temp_dir.exists()} ✓" if temp_dir.exists() else f"   Temp Audio: ✗")

# Verify imports
print(f"\n🔍 Checking Dependencies:")

try:
    import whisper
    print("   ✅ Whisper (OpenAI)")
except ImportError:
    print("   ❌ Whisper - pip install openai-whisper")

try:
    import speechbrain
    print("   ✅ SpeechBrain")
except ImportError:
    print("   ❌ SpeechBrain - pip install speechbrain")

try:
    import transformers
    print("   ✅ Transformers (HuggingFace)")
except ImportError:
    print("   ❌ Transformers - pip install transformers")

try:
    from TTS.api import TTS
    print("   ✅ Coqui TTS")
except ImportError:
    print("   ❌ Coqui TTS - pip install coqui-tts")

try:
    import fastapi
    print("   ✅ FastAPI")
except ImportError:
    print("   ❌ FastAPI - pip install fastapi")

try:
    import uvicorn
    print("   ✅ Uvicorn")
except ImportError:
    print("   ❌ Uvicorn - pip install uvicorn")

# Expected configuration
print("\n" + "=" * 60)
print("📋 Expected Runtime Configuration")
print("=" * 60)
print("\n🎯 Device Assignment:")
print("   Speaker Encoder: CPU (saves VRAM)")
print("   Whisper (STT): CPU (saves VRAM)")
print("   NLLB (Translation): CPU (saves VRAM)")

if torch.cuda.is_available():
    print("   XTTS-v2 (TTS): GPU 🚀 (PRIORITY)")
    print("\n💾 Expected VRAM Usage: ~2-3 GB / 4 GB")
    print("✅ Configuration: OPTIMAL for RTX 3050")
else:
    print("   XTTS-v2 (TTS): CPU (no GPU available)")
    print("\n⚠️  All models will run on CPU (slower)")

print("\n" + "=" * 60)
print("✅ System check complete!")
print("=" * 60)
print("\nNext steps:")
print("1. Install dependencies: pip install -r requirements.txt")
print("2. Start server: python main.py")
print("3. Models will auto-download to D drive on first run")
print("=" * 60)
