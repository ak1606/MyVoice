"""
Text-to-Speech Module with Voice Cloning
Uses Coqui XTTS-v2 for multilingual speech synthesis with speaker voice preservation.
"""

import os
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Union
import tempfile
import uuid

# Configure model cache directory (save to D drive)
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR / "transformers")
os.environ['HF_HOME'] = str(MODELS_DIR / "huggingface")
os.environ['TTS_HOME'] = str(MODELS_DIR / "tts")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Temporary audio output directory
TEMP_AUDIO_DIR = Path(__file__).parent / "temp_audio"
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)


class TextToSpeech:
    """
    XTTS-v2 based text-to-speech engine with voice cloning capabilities.
    Synthesizes speech in multiple languages while preserving the speaker's voice.
    """
    
    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
    
    # XTTS-v2 supported languages
    SUPPORTED_LANGUAGES = {
        "en": "en",
        "english": "en",
        "es": "es",
        "spanish": "es",
        "fr": "fr",
        "french": "fr",
        "de": "de",
        "german": "de",
        "it": "it",
        "italian": "it",
        "pt": "pt",
        "portuguese": "pt",
        "pl": "pl",
        "polish": "pl",
        "tr": "tr",
        "turkish": "tr",
        "ru": "ru",
        "russian": "ru",
        "nl": "nl",
        "dutch": "nl",
        "cs": "cs",
        "czech": "cs",
        "ar": "ar",
        "arabic": "ar",
        "zh": "zh-cn",
        "chinese": "zh-cn",
        "zh-cn": "zh-cn",
        "chinese_simplified": "zh-cn",
        "ja": "ja",
        "japanese": "ja",
        "hu": "hu",
        "hungarian": "hu",
        "ko": "ko",
        "korean": "ko",
        "hi": "hi",
        "hindi": "hi",
    }
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the XTTS-v2 TTS engine.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
        """
        # FORCE GPU for XTTS-v2 - this is the most important model for voice cloning
        # It will use your RTX 3050 GPU for best quality and speed
        if torch.cuda.is_available():
            self.device = "cuda"
            logger.info("🚀 XTTS-v2 will use GPU (RTX 3050) - Priority model for voice cloning!")
        else:
            self.device = "cpu"
            logger.warning("⚠️  GPU not available, XTTS-v2 will use CPU (slower)")
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the XTTS-v2 model."""
        try:
            from TTS.api import TTS
            
            logger.info(f"Loading XTTS-v2 model on {self.device}...")
            logger.info(f"Models will be cached to: {MODELS_DIR / 'tts'}")
            
            # Initialize TTS with XTTS-v2 model (cached to D drive)
            self.model = TTS(
                model_name=self.MODEL_NAME,
                progress_bar=True,
                gpu=(self.device == "cuda")
            )
            
            # Already moved to GPU by TTS initialization if available
            logger.info(f"✅ XTTS-v2 loaded successfully on {self.device}")
            
            logger.info("XTTS-v2 model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load XTTS-v2 model: {e}")
            raise RuntimeError(f"Could not load XTTS-v2 model: {e}")
    
    def _get_language_code(self, language: str) -> str:
        """
        Convert language input to XTTS-v2 language code.
        
        Args:
            language: Language name or code
            
        Returns:
            XTTS-v2 language code
        """
        language = language.lower().strip()
        
        if language in self.SUPPORTED_LANGUAGES:
            return self.SUPPORTED_LANGUAGES[language]
        
        raise ValueError(
            f"Unsupported language for TTS: {language}. "
            f"Supported: {list(set(self.SUPPORTED_LANGUAGES.values()))}"
        )
    
    def synthesize_with_reference(
        self,
        text: str,
        reference_audio_path: str,
        target_language: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Synthesize speech using a reference audio for voice cloning.
        
        This method uses an audio file as reference to clone the speaker's voice.
        
        Args:
            text: Text to synthesize
            reference_audio_path: Path to reference audio file for voice cloning
            target_language: Target language for synthesis
            output_path: Optional path for output audio file
            
        Returns:
            Path to the generated audio file
        """
        if not os.path.exists(reference_audio_path):
            raise FileNotFoundError(f"Reference audio not found: {reference_audio_path}")
        
        if not text or not text.strip():
            raise ValueError("Text to synthesize cannot be empty")
        
        logger.info(f"Synthesizing speech with voice cloning")
        logger.info(f"Text: {text[:100]}...")
        logger.info(f"Reference audio: {reference_audio_path}")
        logger.info(f"Target language: {target_language}")
        
        try:
            # Get language code
            lang_code = self._get_language_code(target_language)
            
            # Generate output path if not provided
            if output_path is None:
                output_path = str(TEMP_AUDIO_DIR / f"output_{uuid.uuid4().hex}.wav")
            
            # Synthesize with voice cloning
            self.model.tts_to_file(
                text=text,
                file_path=output_path,
                speaker_wav=reference_audio_path,
                language=lang_code
            )
            
            logger.info(f"Speech synthesized successfully: {output_path}")
            return output_path
            
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            raise RuntimeError(f"Could not synthesize speech: {e}")
    
    def synthesize_with_embedding(
        self,
        text: str,
        speaker_embedding: np.ndarray,
        target_language: str,
        reference_audio_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Synthesize speech using speaker embedding for voice preservation.
        
        Note: XTTS-v2 primarily uses reference audio for voice cloning.
        The speaker embedding can be used for verification, but the actual
        synthesis relies on reference audio. We'll use a cached reference
        audio sample associated with the user.
        
        For XTTS-v2, we need to use the reference audio directly.
        The speaker embedding from SpeechBrain is used for speaker verification
        but not directly for XTTS synthesis.
        
        Args:
            text: Text to synthesize
            speaker_embedding: Speaker embedding (for verification/future use)
            target_language: Target language for synthesis
            reference_audio_path: Path to user's reference audio
            output_path: Optional path for output audio file
            
        Returns:
            Path to the generated audio file
        """
        # XTTS-v2 requires reference audio for voice cloning
        # The speaker embedding from SpeechBrain is different from what XTTS uses
        # So we use the reference audio directly
        return self.synthesize_with_reference(
            text=text,
            reference_audio_path=reference_audio_path,
            target_language=target_language,
            output_path=output_path
        )
    
    def synthesize_simple(
        self,
        text: str,
        target_language: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Synthesize speech without voice cloning (uses default voice).
        
        Args:
            text: Text to synthesize
            target_language: Target language for synthesis
            output_path: Optional path for output audio file
            
        Returns:
            Path to the generated audio file
        """
        if not text or not text.strip():
            raise ValueError("Text to synthesize cannot be empty")
        
        logger.info(f"Synthesizing speech (default voice)")
        logger.info(f"Text: {text[:100]}...")
        logger.info(f"Target language: {target_language}")
        
        try:
            # Get language code
            lang_code = self._get_language_code(target_language)
            
            # Generate output path if not provided
            if output_path is None:
                output_path = str(TEMP_AUDIO_DIR / f"output_{uuid.uuid4().hex}.wav")
            
            # Get available speakers for multi-speaker models
            # For XTTS-v2, we need a reference audio, so this is limited
            # Use a basic synthesis if no reference is available
            self.model.tts_to_file(
                text=text,
                file_path=output_path,
                language=lang_code
            )
            
            logger.info(f"Speech synthesized successfully: {output_path}")
            return output_path
            
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Speech synthesis failed: {e}")
            raise RuntimeError(f"Could not synthesize speech: {e}")
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported language names."""
        return sorted(set(
            k for k in self.SUPPORTED_LANGUAGES.keys()
            if len(k) > 2
        ))
    
    @staticmethod
    def cleanup_temp_file(file_path: str) -> bool:
        """
        Delete a temporary audio file.
        
        Args:
            file_path: Path to the file to delete
            
        Returns:
            True if deleted successfully
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Temporary file deleted: {file_path}")
                return True
            return False
        except Exception as e:
            logger.warning(f"Could not delete temporary file: {e}")
            return False


# Singleton instance for reuse
_tts_instance: Optional[TextToSpeech] = None


def get_tts_engine() -> TextToSpeech:
    """Get or create the TTS engine singleton."""
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = TextToSpeech()
    return _tts_instance


def synthesize_speech(
    text: str,
    reference_audio_path: str,
    target_language: str,
    output_path: Optional[str] = None
) -> str:
    """
    Convenience function to synthesize speech with voice cloning.
    
    Args:
        text: Text to synthesize
        reference_audio_path: Path to reference audio for voice cloning
        target_language: Target language for synthesis
        output_path: Optional output path
        
    Returns:
        Path to generated audio file
    """
    tts = get_tts_engine()
    return tts.synthesize_with_reference(
        text=text,
        reference_audio_path=reference_audio_path,
        target_language=target_language,
        output_path=output_path
    )
