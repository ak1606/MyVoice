# MyVoice - Personalized Multilingual Speech Translation System

A fully open-source system that translates speech from one language to another while **preserving the speaker's original voice**.

## 🎯 Features

- **Voice Enrollment**: Register your voice profile using a 2-5 minute audio sample
- **Speech-to-Speech Translation**: Translate spoken content while keeping your unique voice
- **Multilingual Support**: Supports 200+ languages for translation
- **Privacy-First**: All processing runs locally, no cloud APIs required
- **Voice Preservation**: Uses advanced voice cloning to maintain speaker identity

## 🏗️ System Architecture

```
[Voice Enrollment Phase]
User uploads voice sample
        ↓
SpeechBrain Speaker Encoder → Speaker Embedding
        ↓
Save Voice Profile (per user)

-------------------------------------

[Translation Phase]
User uploads speech (Language A)
        ↓
Whisper → Speech to Text
        ↓
NLLB → Translate Text
        ↓
XTTS-v2 + Speaker Reference → Synthesized Speech
        ↓
Return Audio (Language B, User's Voice)
```

## 📁 Project Structure

```
MyVoice/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── speaker_encoder.py   # SpeechBrain voice embedding
│   ├── stt.py               # Whisper speech-to-text
│   ├── translation.py       # NLLB text translation
│   ├── tts.py               # XTTS-v2 text-to-speech
│   ├── requirements.txt     # Python dependencies
│   ├── storage/
│   │   ├── embeddings/      # Stored voice profiles
│   │   └── reference_audio/ # Reference audio for TTS
│   └── temp_audio/          # Temporary processing files
├── frontend/
│   └── index.html           # Simple test interface
└── README.md
```

## 🔧 Tech Stack

| Component | Technology |
|-----------|------------|
| Backend Framework | FastAPI + Uvicorn |
| Speaker Embedding | SpeechBrain ECAPA-TDNN |
| Speech-to-Text | OpenAI Whisper (open-source) |
| Translation | Meta NLLB-200 (distilled-600M) |
| Text-to-Speech | Coqui XTTS-v2 |
| Deep Learning | PyTorch |

## 📋 Prerequisites

- **Python 3.9+** (3.10 recommended)
- **CUDA** (optional, for GPU acceleration)
- **FFmpeg** (required for audio processing)
- **8GB+ RAM** (16GB recommended)
- **~8GB disk space** for models (saved to project directory on D drive)

## 🎮 GPU Configuration (RTX 3050 Optimized)

This project is **pre-configured for RTX 3050 (4GB VRAM)** with hybrid GPU/CPU strategy:

| Component | Device | VRAM |
|-----------|--------|------|
| Whisper (STT) | CPU | 0 GB |
| NLLB (Translation) | CPU | 0 GB |
| XTTS-v2 (Voice Cloning) | **GPU** | 2-3 GB |

**All models save to:** `D:\PROJECTS\MyVoice\backend\models\` (NOT C drive)

## 🚀 Installation

### Step 1: Install FFmpeg

**Windows (using Chocolatey):**
```powershell
choco install ffmpeg
```

**Windows (manual):**
1. Download from https://ffmpeg.org/download.html
2. Extract and add to PATH

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

### Step 2: Create Virtual Environment

```powershell
# Navigate to backend directory
cd D:\PROJECTS\MyVoice\backend

# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
.\venv\Scripts\Activate.ps1

# Activate virtual environment (Linux/macOS)
# source venv/bin/activate
```

### Step 3: Install PyTorch

**For CUDA (GPU) - Recommended:**
```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For CPU only:**
```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Step 4: Install Dependencies

```powershell
pip install -r requirements.txt
```

**Note:** First run will download ~5-10GB of model weights:
- Whisper medium: ~1.5GB
- SpeechBrain ECAPA-TDNN: ~100MB
- NLLB-200 distilled: ~2.3GB
- XTTS-v2: ~2GB

### Step 5: Run the Server

```powershell
cd D:\PROJECTS\MyVoice\backend
python main.py
```

The server will start at: **http://localhost:8000**

API Documentation: **http://localhost:8000/docs**

## 🎮 Usage

### Option A: Web Interface

1. Open `frontend/index.html` in a browser
2. Make sure the backend server is running
3. Use the interface to:
   - Enroll your voice
   - Translate speech
   - Manage voice profiles

### Option B: API Calls (curl)

#### 1. Enroll Voice
```bash
curl -X POST "http://localhost:8000/enroll-voice" \
  -F "user_id=john_doe" \
  -F "audio=@/path/to/voice_sample.wav"
```

#### 2. Translate Speech
```bash
curl -X POST "http://localhost:8000/translate-speech" \
  -F "user_id=john_doe" \
  -F "audio=@/path/to/speech.wav" \
  -F "source_language=english" \
  -F "target_language=spanish" \
  --output translated_audio.wav
```

#### 3. Translate Speech (JSON response)
```bash
curl -X POST "http://localhost:8000/translate-speech-json" \
  -F "user_id=john_doe" \
  -F "audio=@/path/to/speech.wav" \
  -F "source_language=english" \
  -F "target_language=french"
```

#### 4. Check Voice Enrollment
```bash
curl "http://localhost:8000/check-voice/john_doe"
```

#### 5. Delete Voice Profile
```bash
curl -X DELETE "http://localhost:8000/delete-voice/john_doe"
```

#### 6. List All Users
```bash
curl "http://localhost:8000/list-users"
```

#### 7. Get Supported Languages
```bash
curl "http://localhost:8000/supported-languages"
```

### Option C: Python Script

```python
import requests

API_URL = "http://localhost:8000"

# Enroll voice
with open("voice_sample.wav", "rb") as f:
    response = requests.post(
        f"{API_URL}/enroll-voice",
        data={"user_id": "john_doe"},
        files={"audio": f}
    )
    print(response.json())

# Translate speech
with open("input_speech.wav", "rb") as f:
    response = requests.post(
        f"{API_URL}/translate-speech-json",
        data={
            "user_id": "john_doe",
            "source_language": "english",
            "target_language": "spanish"
        },
        files={"audio": f}
    )
    result = response.json()
    print(f"Original: {result['original_text']}")
    print(f"Translated: {result['translated_text']}")
    
    # Download audio
    audio_response = requests.get(f"{API_URL}{result['audio_url']}")
    with open("translated.wav", "wb") as out:
        out.write(audio_response.content)
```

## 📚 API Reference

### POST /enroll-voice
Enroll a user's voice for personalized synthesis.

**Parameters:**
- `audio` (file): Voice sample audio (2-5 minutes recommended)
- `user_id` (string): Unique user identifier

**Response:**
```json
{
  "success": true,
  "message": "Voice enrolled successfully for user 'john_doe'",
  "user_id": "john_doe",
  "embedding_path": "/path/to/embedding.npy"
}
```

### POST /translate-speech
Translate speech and return audio file directly.

**Parameters:**
- `audio` (file): Audio to translate
- `user_id` (string): Enrolled user ID
- `source_language` (string): Source language
- `target_language` (string): Target language

**Response:** Audio file (WAV)

### POST /translate-speech-json
Same as above but returns JSON with audio URL.

**Response:**
```json
{
  "success": true,
  "original_text": "Hello, how are you?",
  "translated_text": "Hola, ¿cómo estás?",
  "source_language": "english",
  "target_language": "spanish",
  "audio_url": "/get-audio/output_abc123.wav"
}
```

### DELETE /delete-voice/{user_id}
Delete a user's voice profile.

### GET /check-voice/{user_id}
Check if a user has an enrolled voice.

### GET /list-users
List all enrolled users.

### GET /supported-languages
Get supported languages for each component.

## 🌍 Supported Languages

### Speech-to-Text (Whisper)
English, Spanish, French, German, Italian, Portuguese, Russian, Chinese, Japanese, Korean, Arabic, Hindi, Turkish, Dutch, Polish, Swedish, Danish, Norwegian, Finnish, Greek, Hebrew, Thai, Vietnamese, Indonesian, and many more.

### Translation (NLLB)
200+ languages including all major world languages and many regional languages.

### Text-to-Speech (XTTS-v2)
English, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Chinese (Simplified), Japanese, Hungarian, Korean, Hindi.

## ⚠️ Known Limitations

1. **First request is slow**: Models are loaded on first use (~1-2 minutes)
2. **Memory usage**: Requires 8GB+ RAM when all models are loaded
3. **TTS language support**: XTTS-v2 supports fewer languages than translation
4. **Voice quality**: Depends on enrollment audio quality (use clear, noise-free recordings)

## 🔒 Privacy & Ethics

- All processing runs **locally** - no data sent to external servers
- Voice profiles are stored only for enrolled users
- Users can delete their voice profiles at any time
- Raw audio is not stored permanently
- System prevents cloning of arbitrary voices (only enrolled users)

## 🐛 Troubleshooting

### "CUDA out of memory"
- Use CPU mode by setting `device="cpu"` in model initialization
- Or use smaller Whisper model (change `medium` to `small` in `stt.py`)

### "FFmpeg not found"
- Ensure FFmpeg is installed and in PATH
- Restart terminal after installation

### "Model download fails"
- Check internet connection
- Models are downloaded from HuggingFace Hub
- Try running with VPN if in restricted region

### "Voice sounds different"
- Use higher quality enrollment audio (16kHz+, mono)
- Record 3-5 minutes of clear speech
- Minimize background noise

## 📄 License

This project uses open-source models with their respective licenses:
- Whisper: MIT License
- SpeechBrain: Apache 2.0
- NLLB: CC-BY-NC 4.0 (research use)
- XTTS-v2: Coqui Public Model License

## 🙏 Acknowledgments

- OpenAI for Whisper
- Meta AI for NLLB
- SpeechBrain team for speaker embeddings
- Coqui AI for XTTS-v2
