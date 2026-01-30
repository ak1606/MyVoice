"""
Speaker Encoder Module
Uses SpeechBrain to extract speaker embeddings for voice preservation.
"""

import os
import logging
import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

# Configure model cache directory (save to D drive)
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_HOME'] = str(MODELS_DIR)
os.environ['TRANSFORMERS_CACHE'] = str(MODELS_DIR / "transformers")
os.environ['HF_HOME'] = str(MODELS_DIR / "huggingface")

# Disable symlinks for Windows compatibility (requires admin privileges otherwise)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS'] = '1'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Storage paths
STORAGE_DIR = Path(__file__).parent / "storage" / "embeddings"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)


class SpeakerEncoder:
    """
    SpeechBrain-based speaker encoder for extracting voice embeddings.
    Uses ECAPA-TDNN model for robust speaker representation.
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the speaker encoder.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
        """
        # Force CPU to save VRAM for more important models (XTTS-v2)
        self.device = "cpu"
        self.model = None
        logger.info("Speaker encoder will use CPU (saves VRAM for TTS)")
        self._load_model()
        
    def _load_model(self):
        """Load the SpeechBrain ECAPA-TDNN speaker encoder model."""
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            from huggingface_hub import snapshot_download
            import shutil
            from pathlib import Path as PathlibPath
            
            logger.info("Loading SpeechBrain ECAPA-TDNN speaker encoder...")
            
            # Monkey-patch Path.symlink_to to use copy instead (Windows compatibility)
            original_symlink_to = PathlibPath.symlink_to
            def copy_instead_of_symlink(self, target, target_is_directory=False):
                """Replace symlink with copy for Windows compatibility."""
                try:
                    if not self.exists():
                        if Path(target).is_file():
                            self.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(str(target), str(self))
                        elif Path(target).is_dir():
                            shutil.copytree(str(target), str(self), dirs_exist_ok=True)
                except Exception as e:
                    logger.warning(f"Copy operation failed, trying original symlink: {e}")
                    original_symlink_to(self, target, target_is_directory)
            
            PathlibPath.symlink_to = copy_instead_of_symlink
            
            # Download model files directly without symlinks
            model_dir = MODELS_DIR / "speechbrain" / "spkrec-ecapa-voxceleb"
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Download from HuggingFace Hub
            logger.info("Downloading model files from HuggingFace Hub...")
            cache_dir = snapshot_download(
                repo_id="speechbrain/spkrec-ecapa-voxceleb",
                cache_dir=str(MODELS_DIR / "huggingface"),
                local_files_only=False
            )
            
            # Load the model
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(model_dir),
                run_opts={"device": self.device}
            )
            
            # Restore original symlink_to
            PathlibPath.symlink_to = original_symlink_to
            
            logger.info(f"Speaker encoder loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load speaker encoder: {e}")
            raise RuntimeError(f"Could not load speaker encoder model: {e}")
    
    def _preprocess_audio(self, audio_path: str) -> torch.Tensor:
        """
        Preprocess audio file for speaker embedding extraction.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Preprocessed audio tensor
        """
        try:
            # Load audio using torchaudio
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Resample to 16kHz if necessary (required by ECAPA-TDNN)
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=16000
                )
                waveform = resampler(waveform)
            
            logger.info(f"Audio preprocessed: {waveform.shape}, resampled to 16kHz")
            return waveform
            
        except Exception as e:
            logger.error(f"Audio preprocessing failed: {e}")
            raise ValueError(f"Could not preprocess audio: {e}")
    
    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """
        Extract speaker embedding from an audio file.
        
        Args:
            audio_path: Path to the audio file (wav, mp3, etc.)
            
        Returns:
            Speaker embedding as numpy array
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Extracting speaker embedding from: {audio_path}")
        
        try:
            # Preprocess audio
            waveform = self._preprocess_audio(audio_path)
            
            # Extract embedding using SpeechBrain
            with torch.no_grad():
                embedding = self.model.encode_batch(waveform)
            
            # Convert to numpy and flatten
            embedding_np = embedding.squeeze().cpu().numpy()
            
            logger.info(f"Embedding extracted successfully, shape: {embedding_np.shape}")
            return embedding_np
            
        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}")
            raise RuntimeError(f"Could not extract speaker embedding: {e}")
    
    def save_embedding(self, user_id: str, embedding: np.ndarray) -> str:
        """
        Save speaker embedding to disk.
        
        Args:
            user_id: Unique identifier for the user
            embedding: Speaker embedding numpy array
            
        Returns:
            Path to the saved embedding file
        """
        # Sanitize user_id for filename
        safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        embedding_path = STORAGE_DIR / f"{safe_user_id}.npy"
        
        try:
            np.save(embedding_path, embedding)
            logger.info(f"Embedding saved for user '{user_id}' at: {embedding_path}")
            return str(embedding_path)
            
        except Exception as e:
            logger.error(f"Failed to save embedding: {e}")
            raise RuntimeError(f"Could not save embedding: {e}")
    
    def load_embedding(self, user_id: str) -> np.ndarray:
        """
        Load speaker embedding from disk.
        
        Args:
            user_id: Unique identifier for the user
            
        Returns:
            Speaker embedding numpy array
        """
        safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        embedding_path = STORAGE_DIR / f"{safe_user_id}.npy"
        
        if not embedding_path.exists():
            raise FileNotFoundError(f"No voice profile found for user: {user_id}")
        
        try:
            embedding = np.load(embedding_path)
            logger.info(f"Embedding loaded for user '{user_id}', shape: {embedding.shape}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to load embedding: {e}")
            raise RuntimeError(f"Could not load embedding: {e}")
    
    def delete_embedding(self, user_id: str) -> bool:
        """
        Delete speaker embedding from disk.
        
        Args:
            user_id: Unique identifier for the user
            
        Returns:
            True if deleted successfully
        """
        safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        embedding_path = STORAGE_DIR / f"{safe_user_id}.npy"
        
        if not embedding_path.exists():
            raise FileNotFoundError(f"No voice profile found for user: {user_id}")
        
        try:
            os.remove(embedding_path)
            logger.info(f"Embedding deleted for user '{user_id}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete embedding: {e}")
            raise RuntimeError(f"Could not delete embedding: {e}")
    
    def user_exists(self, user_id: str) -> bool:
        """
        Check if a user has an enrolled voice profile.
        
        Args:
            user_id: Unique identifier for the user
            
        Returns:
            True if user has a voice profile
        """
        safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        embedding_path = STORAGE_DIR / f"{safe_user_id}.npy"
        return embedding_path.exists()
    
    def get_embedding_path(self, user_id: str) -> str:
        """
        Get the path to a user's embedding file.
        
        Args:
            user_id: Unique identifier for the user
            
        Returns:
            Path to the embedding file
        """
        safe_user_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
        return str(STORAGE_DIR / f"{safe_user_id}.npy")


# Singleton instance for reuse
_encoder_instance: Optional[SpeakerEncoder] = None


def get_speaker_encoder() -> SpeakerEncoder:
    """Get or create the speaker encoder singleton."""
    global _encoder_instance
    if _encoder_instance is None:
        _encoder_instance = SpeakerEncoder()
    return _encoder_instance


def enroll_voice(user_id: str, audio_path: str) -> Tuple[str, np.ndarray]:
    """
    Convenience function to enroll a user's voice.
    
    Args:
        user_id: Unique identifier for the user
        audio_path: Path to the voice sample audio file
        
    Returns:
        Tuple of (embedding_path, embedding)
    """
    encoder = get_speaker_encoder()
    embedding = encoder.extract_embedding(audio_path)
    embedding_path = encoder.save_embedding(user_id, embedding)
    return embedding_path, embedding
