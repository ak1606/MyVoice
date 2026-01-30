"""
Translation Module
Uses Meta's NLLB (No Language Left Behind) for multilingual text translation.
Model: facebook/nllb-200-distilled-600M
"""

import logging
from typing import Optional, Dict, List
import torch
import os
from pathlib import Path

# Configure model cache directory (save to D drive)
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR / "transformers")
os.environ['HF_HOME'] = str(MODELS_DIR / "huggingface")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextTranslator:
    """
    NLLB-based text translator supporting 200+ languages.
    Uses the distilled 600M parameter model for efficiency.
    """
    
    MODEL_NAME = "facebook/nllb-200-distilled-600M"
    
    # NLLB language codes (Flores-200 codes)
    # Format: language_script (e.g., eng_Latn for English Latin script)
    NLLB_LANGUAGE_CODES = {
        # Common languages
        "en": "eng_Latn",
        "english": "eng_Latn",
        "es": "spa_Latn",
        "spanish": "spa_Latn",
        "fr": "fra_Latn",
        "french": "fra_Latn",
        "de": "deu_Latn",
        "german": "deu_Latn",
        "it": "ita_Latn",
        "italian": "ita_Latn",
        "pt": "por_Latn",
        "portuguese": "por_Latn",
        "ru": "rus_Cyrl",
        "russian": "rus_Cyrl",
        "zh": "zho_Hans",
        "chinese": "zho_Hans",
        "chinese_simplified": "zho_Hans",
        "chinese_traditional": "zho_Hant",
        "ja": "jpn_Jpan",
        "japanese": "jpn_Jpan",
        "ko": "kor_Hang",
        "korean": "kor_Hang",
        "ar": "arb_Arab",
        "arabic": "arb_Arab",
        "hi": "hin_Deva",
        "hindi": "hin_Deva",
        "tr": "tur_Latn",
        "turkish": "tur_Latn",
        "nl": "nld_Latn",
        "dutch": "nld_Latn",
        "pl": "pol_Latn",
        "polish": "pol_Latn",
        "sv": "swe_Latn",
        "swedish": "swe_Latn",
        "da": "dan_Latn",
        "danish": "dan_Latn",
        "no": "nob_Latn",
        "norwegian": "nob_Latn",
        "fi": "fin_Latn",
        "finnish": "fin_Latn",
        "el": "ell_Grek",
        "greek": "ell_Grek",
        "he": "heb_Hebr",
        "hebrew": "heb_Hebr",
        "th": "tha_Thai",
        "thai": "tha_Thai",
        "vi": "vie_Latn",
        "vietnamese": "vie_Latn",
        "id": "ind_Latn",
        "indonesian": "ind_Latn",
        "ms": "zsm_Latn",
        "malay": "zsm_Latn",
        "tl": "tgl_Latn",
        "filipino": "tgl_Latn",
        "tagalog": "tgl_Latn",
        "uk": "ukr_Cyrl",
        "ukrainian": "ukr_Cyrl",
        "cs": "ces_Latn",
        "czech": "ces_Latn",
        "ro": "ron_Latn",
        "romanian": "ron_Latn",
        "hu": "hun_Latn",
        "hungarian": "hun_Latn",
        "bg": "bul_Cyrl",
        "bulgarian": "bul_Cyrl",
        "hr": "hrv_Latn",
        "croatian": "hrv_Latn",
        "sk": "slk_Latn",
        "slovak": "slk_Latn",
        "sl": "slv_Latn",
        "slovenian": "slv_Latn",
        "lt": "lit_Latn",
        "lithuanian": "lit_Latn",
        "lv": "lvs_Latn",
        "latvian": "lvs_Latn",
        "et": "est_Latn",
        "estonian": "est_Latn",
        "bn": "ben_Beng",
        "bengali": "ben_Beng",
        "ta": "tam_Taml",
        "tamil": "tam_Taml",
        "te": "tel_Telu",
        "telugu": "tel_Telu",
        "mr": "mar_Deva",
        "marathi": "mar_Deva",
        "gu": "guj_Gujr",
        "gujarati": "guj_Gujr",
        "kn": "kan_Knda",
        "kannada": "kan_Knda",
        "ml": "mal_Mlym",
        "malayalam": "mal_Mlym",
        "pa": "pan_Guru",
        "punjabi": "pan_Guru",
        "ur": "urd_Arab",
        "urdu": "urd_Arab",
        "fa": "pes_Arab",
        "persian": "pes_Arab",
        "farsi": "pes_Arab",
        "sw": "swh_Latn",
        "swahili": "swh_Latn",
        "af": "afr_Latn",
        "afrikaans": "afr_Latn",
        "ca": "cat_Latn",
        "catalan": "cat_Latn",
        "eu": "eus_Latn",
        "basque": "eus_Latn",
        "gl": "glg_Latn",
        "galician": "glg_Latn",
        "is": "isl_Latn",
        "icelandic": "isl_Latn",
        "mt": "mlt_Latn",
        "maltese": "mlt_Latn",
        "cy": "cym_Latn",
        "welsh": "cym_Latn",
        "ga": "gle_Latn",
        "irish": "gle_Latn",
    }
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the NLLB translator.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
        """
        # Force CPU to save VRAM for XTTS-v2 (most important for voice cloning)
        self.device = "cpu"
        self.model = None
        self.tokenizer = None
        logger.info("NLLB translator will use CPU (saves VRAM for TTS)")
        self._load_model()
    
    def _load_model(self):
        """Load the NLLB model and tokenizer."""
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            
            logger.info(f"Loading NLLB model '{self.MODEL_NAME}' on {self.device}...")
            logger.info(f"Models will be cached to: {MODELS_DIR}")
            
            # Load tokenizer (cached to D drive)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.MODEL_NAME,
                cache_dir=str(MODELS_DIR / "transformers")
            )
            
            # Load model (cached to D drive)
            # Force safetensors format to avoid torch.load security issues
            # Set use_safetensors=True to only accept safetensors format
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.MODEL_NAME,
                cache_dir=str(MODELS_DIR / "transformers"),
                use_safetensors=True,
                trust_remote_code=True,
                force_download=False,
                resume_download=True
            )
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.info("NLLB model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load NLLB model: {e}")
            raise RuntimeError(f"Could not load NLLB model: {e}")
    
    def _get_nllb_code(self, language: str) -> str:
        """
        Convert language input to NLLB language code.
        
        Args:
            language: Language name or code
            
        Returns:
            NLLB Flores-200 language code
        """
        language = language.lower().strip()
        
        # Direct lookup
        if language in self.NLLB_LANGUAGE_CODES:
            return self.NLLB_LANGUAGE_CODES[language]
        
        # Check if it's already a valid NLLB code (contains underscore)
        if "_" in language and len(language) == 8:
            return language
        
        raise ValueError(
            f"Unknown language: {language}. "
            f"Supported languages: {list(set(self.NLLB_LANGUAGE_CODES.values()))}"
        )
    
    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
        max_length: int = 1024
    ) -> Dict[str, str]:
        """
        Translate text from source language to target language.
        
        Args:
            text: Text to translate
            source_language: Source language name or code
            target_language: Target language name or code
            max_length: Maximum length of generated translation
            
        Returns:
            Dictionary with translation results:
            - translated_text: Translated text
            - source_language: Normalized source language code
            - target_language: Normalized target language code
        """
        if not text or not text.strip():
            raise ValueError("Text to translate cannot be empty")
        
        logger.info(f"Translating from {source_language} to {target_language}")
        logger.info(f"Input text: {text[:100]}...")
        
        try:
            # Convert to NLLB codes
            src_lang = self._get_nllb_code(source_language)
            tgt_lang = self._get_nllb_code(target_language)
            
            logger.info(f"NLLB codes: {src_lang} -> {tgt_lang}")
            
            # Set source language for tokenizer
            self.tokenizer.src_lang = src_lang
            
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get target language token ID
            forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
            
            # Generate translation
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=max_length,
                    num_beams=5,
                    early_stopping=True
                )
            
            # Decode translation
            translated_text = self.tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True
            )[0]
            
            result = {
                "translated_text": translated_text.strip(),
                "source_language": src_lang,
                "target_language": tgt_lang,
                "original_text": text
            }
            
            logger.info(f"Translation complete: {translated_text[:100]}...")
            
            return result
            
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            raise RuntimeError(f"Could not translate text: {e}")
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported language names."""
        # Return unique language names (not codes)
        return sorted(set(
            k for k in self.NLLB_LANGUAGE_CODES.keys()
            if len(k) > 2  # Filter out 2-letter codes
        ))


# Singleton instance for reuse
_translator_instance: Optional[TextTranslator] = None


def get_translator() -> TextTranslator:
    """Get or create the translator singleton."""
    global _translator_instance
    if _translator_instance is None:
        _translator_instance = TextTranslator()
    return _translator_instance


def translate_text(
    text: str,
    source_language: str,
    target_language: str
) -> Dict[str, str]:
    """
    Convenience function to translate text.
    
    Args:
        text: Text to translate
        source_language: Source language
        target_language: Target language
        
    Returns:
        Translation results dictionary
    """
    translator = get_translator()
    return translator.translate(text, source_language, target_language)
