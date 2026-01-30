"""
MyVoice - Personalized Multilingual Speech Translation System
FastAPI Backend Application

This is the main entry point for the MyVoice API server.
It provides endpoints for:
- Voice enrollment (speaker embedding extraction)
- Speech-to-speech translation with voice preservation
- Voice profile management
"""

# CRITICAL: Set environment variables BEFORE any imports
# This disables HuggingFace Hub symlinks (requires admin privileges on Windows)
import os
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import uuid
import shutil
import logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
TEMP_AUDIO_DIR = BASE_DIR / "temp_audio"
STORAGE_DIR = BASE_DIR / "storage"
EMBEDDINGS_DIR = STORAGE_DIR / "embeddings"
REFERENCE_AUDIO_DIR = STORAGE_DIR / "reference_audio"

# Create directories
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Global model instances (lazy loaded)
speaker_encoder = None
stt_engine = None
translator = None
tts_engine = None


def get_speaker_encoder():
    """Lazy load speaker encoder."""
    global speaker_encoder
    if speaker_encoder is None:
        from speaker_encoder import SpeakerEncoder
        logger.info("Initializing Speaker Encoder...")
        speaker_encoder = SpeakerEncoder()
    return speaker_encoder


def get_stt_engine():
    """Lazy load STT engine."""
    global stt_engine
    if stt_engine is None:
        from stt import SpeechToText
        logger.info("Initializing Speech-to-Text engine...")
        stt_engine = SpeechToText(model_size="medium")
    return stt_engine


def get_translator():
    """Lazy load translator."""
    global translator
    if translator is None:
        from translation import TextTranslator
        logger.info("Initializing Text Translator...")
        translator = TextTranslator()
    return translator


def get_tts_engine():
    """Lazy load TTS engine."""
    global tts_engine
    if tts_engine is None:
        from tts import TextToSpeech
        logger.info("Initializing Text-to-Speech engine...")
        tts_engine = TextToSpeech()
    return tts_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("=" * 60)
    logger.info("MyVoice API Server Starting...")
    logger.info("=" * 60)
    logger.info(f"Temp audio directory: {TEMP_AUDIO_DIR}")
    logger.info(f"Storage directory: {STORAGE_DIR}")
    logger.info("Models will be loaded on first request (lazy loading)")
    logger.info("=" * 60)
    yield
    # Cleanup on shutdown
    logger.info("MyVoice API Server Shutting Down...")
    # Clean up temp files
    for f in TEMP_AUDIO_DIR.glob("*"):
        try:
            f.unlink()
        except:
            pass


# Create FastAPI app
app = FastAPI(
    title="MyVoice API",
    description="Personalized Multilingual Speech Translation System with Voice Preservation",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Response models
class EnrollmentResponse(BaseModel):
    success: bool
    message: str
    user_id: str
    embedding_path: str


class TranslationResponse(BaseModel):
    success: bool
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    audio_url: str


class DeleteResponse(BaseModel):
    success: bool
    message: str
    user_id: str


class HealthResponse(BaseModel):
    status: str
    message: str


# Helper functions
def save_upload_file(upload_file: UploadFile, destination: Path) -> str:
    """Save uploaded file to disk."""
    try:
        with open(destination, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
        return str(destination)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")


def cleanup_temp_file(file_path: str):
    """Background task to clean up temporary files."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temp file: {file_path}")
    except Exception as e:
        logger.warning(f"Could not clean up temp file {file_path}: {e}")


def get_user_reference_audio_path(user_id: str) -> Path:
    """Get the path to a user's reference audio file."""
    safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
    return REFERENCE_AUDIO_DIR / f"{safe_user_id}_reference.wav"


# API Endpoints

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check."""
    return HealthResponse(
        status="ok",
        message="MyVoice API is running. Visit /docs for API documentation."
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        message="Server is healthy"
    )


@app.post("/enroll-voice", response_model=EnrollmentResponse)
async def enroll_voice(
    audio: UploadFile = File(..., description="Voice sample audio file (2-5 minutes recommended)"),
    user_id: str = Form(..., description="Unique user identifier")
):
    """
    Enroll a user's voice for personalized speech synthesis.
    
    This endpoint:
    1. Accepts an audio file containing the user's voice sample
    2. Extracts a speaker embedding using SpeechBrain
    3. Saves both the embedding and a reference audio for later use
    
    The audio should be:
    - 2-5 minutes of clear speech
    - Single speaker only
    - Minimal background noise
    - WAV or common audio format
    """
    logger.info(f"Voice enrollment request for user: {user_id}")
    
    # Validate user_id
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    
    # Validate audio file
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")
    
    # Save uploaded audio temporarily
    temp_audio_path = TEMP_AUDIO_DIR / f"enroll_{uuid.uuid4().hex}_{audio.filename}"
    
    try:
        save_upload_file(audio, temp_audio_path)
        logger.info(f"Audio saved temporarily: {temp_audio_path}")
        
        # Get speaker encoder
        encoder = get_speaker_encoder()
        
        # Extract speaker embedding
        logger.info("Extracting speaker embedding...")
        embedding = encoder.extract_embedding(str(temp_audio_path))
        
        # Save embedding
        embedding_path = encoder.save_embedding(user_id, embedding)
        logger.info(f"Embedding saved: {embedding_path}")
        
        # Save reference audio for TTS (XTTS needs audio reference)
        reference_audio_path = get_user_reference_audio_path(user_id)
        shutil.copy(temp_audio_path, reference_audio_path)
        logger.info(f"Reference audio saved: {reference_audio_path}")
        
        return EnrollmentResponse(
            success=True,
            message=f"Voice enrolled successfully for user '{user_id}'",
            user_id=user_id,
            embedding_path=embedding_path
        )
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Enrollment failed: {e}")
        raise HTTPException(status_code=500, detail=f"Voice enrollment failed: {e}")
    finally:
        # Clean up temporary file
        if temp_audio_path.exists():
            temp_audio_path.unlink()


@app.post("/translate-speech")
async def translate_speech(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(..., description="Audio file to translate"),
    user_id: str = Form(..., description="User ID for voice profile"),
    source_language: str = Form(..., description="Source language (e.g., 'english', 'en')"),
    target_language: str = Form(..., description="Target language (e.g., 'spanish', 'es')")
):
    """
    Translate speech from one language to another while preserving the user's voice.
    
    This endpoint performs the complete translation pipeline:
    1. Speech-to-Text (Whisper) - Transcribe input audio
    2. Text Translation (NLLB) - Translate to target language
    3. Text-to-Speech (XTTS-v2) - Synthesize with user's voice
    
    Returns:
    - JSON with transcription and translation details
    - Audio file URL for the synthesized speech
    """
    logger.info("=" * 60)
    logger.info("SPEECH TRANSLATION PIPELINE STARTED")
    logger.info(f"User: {user_id}")
    logger.info(f"Languages: {source_language} -> {target_language}")
    logger.info("=" * 60)
    
    # Validate inputs
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    
    if not source_language or not source_language.strip():
        raise HTTPException(status_code=400, detail="source_language is required")
    
    if not target_language or not target_language.strip():
        raise HTTPException(status_code=400, detail="target_language is required")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")
    
    # Check if user has enrolled voice
    encoder = get_speaker_encoder()
    if not encoder.user_exists(user_id):
        raise HTTPException(
            status_code=404,
            detail=f"No voice profile found for user '{user_id}'. Please enroll first."
        )
    
    # Check reference audio exists
    reference_audio_path = get_user_reference_audio_path(user_id)
    if not reference_audio_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Reference audio not found for user '{user_id}'. Please re-enroll."
        )
    
    # Save input audio temporarily
    input_audio_path = TEMP_AUDIO_DIR / f"input_{uuid.uuid4().hex}_{audio.filename}"
    output_audio_path = TEMP_AUDIO_DIR / f"output_{uuid.uuid4().hex}.wav"
    
    try:
        save_upload_file(audio, input_audio_path)
        logger.info(f"Input audio saved: {input_audio_path}")
        
        # STEP 1: Speech-to-Text
        logger.info("-" * 40)
        logger.info("STEP 1: Speech-to-Text (Whisper)")
        logger.info("-" * 40)
        
        stt = get_stt_engine()
        transcription = stt.transcribe(
            str(input_audio_path),
            source_language=source_language
        )
        original_text = transcription["text"]
        detected_language = transcription["language"]
        
        logger.info(f"Transcribed: {original_text[:100]}...")
        logger.info(f"Detected language: {detected_language}")
        
        # STEP 2: Text Translation
        logger.info("-" * 40)
        logger.info("STEP 2: Text Translation (NLLB)")
        logger.info("-" * 40)
        
        trans = get_translator()
        translation = trans.translate(
            text=original_text,
            source_language=source_language,
            target_language=target_language
        )
        translated_text = translation["translated_text"]
        
        logger.info(f"Translated: {translated_text[:100]}...")
        
        # STEP 3: Text-to-Speech with Voice Cloning
        logger.info("-" * 40)
        logger.info("STEP 3: Text-to-Speech (XTTS-v2)")
        logger.info("-" * 40)
        
        tts = get_tts_engine()
        output_path = tts.synthesize_with_reference(
            text=translated_text,
            reference_audio_path=str(reference_audio_path),
            target_language=target_language,
            output_path=str(output_audio_path)
        )
        
        logger.info(f"Speech synthesized: {output_path}")
        
        # Clean up input audio
        if input_audio_path.exists():
            input_audio_path.unlink()
        
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        
        # Return audio file directly
        return FileResponse(
            path=output_path,
            media_type="audio/wav",
            filename=f"translated_{user_id}_{target_language}.wav",
            headers={
                "X-Original-Text": original_text[:200],
                "X-Translated-Text": translated_text[:200],
                "X-Source-Language": source_language,
                "X-Target-Language": target_language
            },
            background=background_tasks
        )
        
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Translation pipeline failed: {e}")
        # Clean up on error
        if input_audio_path.exists():
            input_audio_path.unlink()
        if output_audio_path.exists():
            output_audio_path.unlink()
        raise HTTPException(status_code=500, detail=f"Translation failed: {e}")


@app.post("/translate-speech-json")
async def translate_speech_json(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(..., description="Audio file to translate"),
    user_id: str = Form(..., description="User ID for voice profile"),
    source_language: str = Form(..., description="Source language"),
    target_language: str = Form(..., description="Target language")
):
    """
    Same as /translate-speech but returns JSON with audio URL instead of direct file.
    Use /get-audio/{filename} to download the audio file.
    """
    logger.info("=" * 60)
    logger.info("SPEECH TRANSLATION PIPELINE STARTED (JSON response)")
    logger.info(f"User: {user_id}")
    logger.info(f"Languages: {source_language} -> {target_language}")
    logger.info("=" * 60)
    
    # Validate inputs
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    
    if not source_language or not source_language.strip():
        raise HTTPException(status_code=400, detail="source_language is required")
    
    if not target_language or not target_language.strip():
        raise HTTPException(status_code=400, detail="target_language is required")
    
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")
    
    # Check if user has enrolled voice
    encoder = get_speaker_encoder()
    if not encoder.user_exists(user_id):
        raise HTTPException(
            status_code=404,
            detail=f"No voice profile found for user '{user_id}'. Please enroll first."
        )
    
    # Check reference audio exists
    reference_audio_path = get_user_reference_audio_path(user_id)
    if not reference_audio_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Reference audio not found for user '{user_id}'. Please re-enroll."
        )
    
    # Generate unique filename for output
    output_filename = f"output_{uuid.uuid4().hex}.wav"
    input_audio_path = TEMP_AUDIO_DIR / f"input_{uuid.uuid4().hex}_{audio.filename}"
    output_audio_path = TEMP_AUDIO_DIR / output_filename
    
    try:
        save_upload_file(audio, input_audio_path)
        logger.info(f"Input audio saved: {input_audio_path}")
        
        # STEP 1: Speech-to-Text
        logger.info("STEP 1: Speech-to-Text (Whisper)")
        stt = get_stt_engine()
        transcription = stt.transcribe(
            str(input_audio_path),
            source_language=source_language
        )
        original_text = transcription["text"]
        
        # STEP 2: Text Translation
        logger.info("STEP 2: Text Translation (NLLB)")
        trans = get_translator()
        translation = trans.translate(
            text=original_text,
            source_language=source_language,
            target_language=target_language
        )
        translated_text = translation["translated_text"]
        
        # STEP 3: Text-to-Speech with Voice Cloning
        logger.info("STEP 3: Text-to-Speech (XTTS-v2)")
        tts = get_tts_engine()
        tts.synthesize_with_reference(
            text=translated_text,
            reference_audio_path=str(reference_audio_path),
            target_language=target_language,
            output_path=str(output_audio_path)
        )
        
        # Clean up input audio
        if input_audio_path.exists():
            input_audio_path.unlink()
        
        # Schedule output cleanup (after 5 minutes)
        # Note: In production, use a proper cleanup strategy
        
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        
        return JSONResponse({
            "success": True,
            "original_text": original_text,
            "translated_text": translated_text,
            "source_language": source_language,
            "target_language": target_language,
            "audio_url": f"/get-audio/{output_filename}",
            "audio_filename": output_filename
        })
        
    except Exception as e:
        logger.error(f"Translation pipeline failed: {e}")
        if input_audio_path.exists():
            input_audio_path.unlink()
        if output_audio_path.exists():
            output_audio_path.unlink()
        raise HTTPException(status_code=500, detail=f"Translation failed: {e}")


@app.get("/get-audio/{filename}")
async def get_audio(filename: str, background_tasks: BackgroundTasks):
    """Download a generated audio file."""
    # Security: only allow access to temp_audio directory
    safe_filename = os.path.basename(filename)
    file_path = TEMP_AUDIO_DIR / safe_filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Schedule cleanup after download
    background_tasks.add_task(cleanup_temp_file, str(file_path))
    
    return FileResponse(
        path=str(file_path),
        media_type="audio/wav",
        filename=safe_filename
    )


@app.delete("/delete-voice/{user_id}", response_model=DeleteResponse)
async def delete_voice(user_id: str):
    """
    Delete a user's voice profile.
    
    This removes:
    - Speaker embedding
    - Reference audio file
    """
    logger.info(f"Delete voice profile request for user: {user_id}")
    
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    
    encoder = get_speaker_encoder()
    
    if not encoder.user_exists(user_id):
        raise HTTPException(
            status_code=404,
            detail=f"No voice profile found for user '{user_id}'"
        )
    
    try:
        # Delete embedding
        encoder.delete_embedding(user_id)
        
        # Delete reference audio
        reference_audio_path = get_user_reference_audio_path(user_id)
        if reference_audio_path.exists():
            reference_audio_path.unlink()
            logger.info(f"Reference audio deleted: {reference_audio_path}")
        
        return DeleteResponse(
            success=True,
            message=f"Voice profile deleted for user '{user_id}'",
            user_id=user_id
        )
        
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=f"Could not delete voice profile: {e}")


@app.get("/check-voice/{user_id}")
async def check_voice_enrollment(user_id: str):
    """Check if a user has an enrolled voice profile."""
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    
    encoder = get_speaker_encoder()
    exists = encoder.user_exists(user_id)
    
    reference_audio_path = get_user_reference_audio_path(user_id)
    has_reference = reference_audio_path.exists()
    
    return {
        "user_id": user_id,
        "enrolled": exists and has_reference,
        "has_embedding": exists,
        "has_reference_audio": has_reference
    }


@app.get("/supported-languages")
async def get_supported_languages():
    """Get list of supported languages for each component."""
    stt = get_stt_engine()
    trans = get_translator()
    tts = get_tts_engine()
    
    return {
        "speech_to_text": stt.get_supported_languages(),
        "translation": trans.get_supported_languages(),
        "text_to_speech": tts.get_supported_languages(),
        "note": "For best results, use common language codes like 'en', 'es', 'fr', 'de', etc."
    }


@app.get("/list-users")
async def list_enrolled_users():
    """List all users with enrolled voice profiles."""
    try:
        users = []
        for embedding_file in EMBEDDINGS_DIR.glob("*.npy"):
            user_id = embedding_file.stem
            reference_exists = get_user_reference_audio_path(user_id).exists()
            users.append({
                "user_id": user_id,
                "has_reference_audio": reference_exists
            })
        return {"users": users, "count": len(users)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not list users: {e}")


# Run the server
if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("MyVoice - Speech Translation with Voice Preservation")
    print("=" * 60)
    print("Starting server at http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    print("=" * 60)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
