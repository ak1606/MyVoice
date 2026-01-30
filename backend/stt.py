"""
Speech-to-Text Module
Uses OpenAI Whisper (open-source) for multilingual speech recognition.
"""

import os
import logging
import torch
from pathlib import Path
from typing import Optional, Dict, Any

# Configure model cache directory (save to D drive)
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_HOME'] = str(MODELS_DIR)
os.environ['XDG_CACHE_HOME'] = str(MODELS_DIR)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeechToText:
    """
    Whisper-based speech-to-text engine.
    Supports multilingual transcription with automatic language detection.
    """
    
    # Whisper model sizes: tiny, base, small, medium, large, large-v2, large-v3
    # Larger models are more accurate but slower
    DEFAULT_MODEL = "medium"
    
    # Language code mapping for common languages
    LANGUAGE_CODES = {
        "english": "en",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "italian": "it",
        "portuguese": "pt",
        "russian": "ru",
        "chinese": "zh",
        "japanese": "ja",
        "korean": "ko",
        "arabic": "ar",
        "hindi": "hi",
        "turkish": "tr",
        "dutch": "nl",
        "polish": "pl",
        "swedish": "sv",
        "danish": "da",
        "norwegian": "no",
        "finnish": "fi",
        "greek": "el",
        "hebrew": "he",
        "thai": "th",
        "vietnamese": "vi",
        "indonesian": "id",
        "malay": "ms",
        "filipino": "tl",
        "ukrainian": "uk",
        "czech": "cs",
        "romanian": "ro",
        "hungarian": "hu",
    }
    
    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: Optional[str] = None
    ):
        """
        Initialize the Whisper STT engine.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.model_size = model_size
        # Force CPU to save VRAM for XTTS-v2 (most important for voice cloning)
        self.device = "cpu"
        self.model = None
        logger.info("Whisper will use CPU (saves VRAM for TTS)")
        self._load_model()
    
    def _load_model(self):
        """Load the Whisper model."""
        try:
            import whisper
            
            logger.info(f"Loading Whisper model '{self.model_size}' on {self.device}...")
            logger.info(f"Models will be saved to: {MODELS_DIR}")
            
            # Set download root for Whisper
            self.model = whisper.load_model(
                self.model_size,
                device=self.device,
                download_root=str(MODELS_DIR / "whisper")
            )
            
            logger.info(f"Whisper model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise RuntimeError(f"Could not load Whisper model: {e}")
    
    def _normalize_language(self, language: Optional[str]) -> Optional[str]:
        """
        Normalize language input to Whisper language code.
        
        Args:
            language: Language name or code
            
        Returns:
            Normalized language code or None for auto-detection
        """
        if language is None:
            return None
        
        language = language.lower().strip()
        
        # Check if it's already a valid code
        if len(language) == 2:
            return language
        
        # Look up in mapping
        return self.LANGUAGE_CODES.get(language, language)
    
    def transcribe(
        self,
        audio_path: str,
        source_language: Optional[str] = None,
        task: str = "transcribe"
    ) -> Dict[str, Any]:
        """
        Transcribe audio to text.
        
        Args:
            audio_path: Path to the audio file
            source_language: Source language (None for auto-detect)
            task: 'transcribe' or 'translate' (translate always outputs English)
            
        Returns:
            Dictionary with transcription results:
            - text: Transcribed text
            - language: Detected language
            - segments: Detailed segments with timestamps
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Transcribing audio: {audio_path}")
        logger.info(f"Source language: {source_language or 'auto-detect'}")
        
        try:
            # Normalize language code
            language = self._normalize_language(source_language)
            
            # Transcription options
            options = {
                "task": task,
                "verbose": False,
            }
            
            if language:
                options["language"] = language
            
            # Run transcription
            result = self.model.transcribe(audio_path, **options)
            
            # Extract results
            transcription = {
                "text": result["text"].strip(),
                "language": result.get("language", language),
                "segments": [
                    {
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": seg["text"].strip()
                    }
                    for seg in result.get("segments", [])
                ]
            }
            
            logger.info(f"Transcription complete. Detected language: {transcription['language']}")
            logger.info(f"Transcribed text: {transcription['text'][:100]}...")
            
            return transcription
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise RuntimeError(f"Could not transcribe audio: {e}")
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get dictionary of supported languages."""
        return self.LANGUAGE_CODES.copy()


# Singleton instance for reuse
_stt_instance: Optional[SpeechToText] = None


def get_stt_engine(model_size: str = "medium") -> SpeechToText:
    """Get or create the STT engine singleton."""
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = SpeechToText(model_size=model_size)
    return _stt_instance


def transcribe_audio(
    audio_path: str,
    source_language: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to transcribe audio.
    
    Args:
        audio_path: Path to the audio file
        source_language: Source language (None for auto-detect)
        
    Returns:
        Transcription results dictionary
    """
    stt = get_stt_engine()
    return stt.transcribe(audio_path, source_language)
