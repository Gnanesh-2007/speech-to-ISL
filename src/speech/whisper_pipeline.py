"""
Speech-to-Text Recognition Module using OpenAI Whisper.
Converts spoken audio (files, bytes, uploaded streams, or mic recordings)
into clean English text for downstream Deep Learning models.
"""

import os
import sys
import shutil
import tempfile
import logging
from typing import Dict, Optional, Union, BinaryIO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _ensure_ffmpeg_on_path():
    """Ensure ffmpeg executable is discovered by Whisper."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_dir = os.path.dirname(ffmpeg_exe)
        canonical_exe = os.path.join(ffmpeg_dir, "ffmpeg.exe")
        if not os.path.exists(canonical_exe):
            shutil.copyfile(ffmpeg_exe, canonical_exe)
        if ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    except Exception as e:
        logger.warning(f"Could not configure imageio-ffmpeg on PATH: {e}")

class SpeechRecognitionPipeline:
    """Production Speech Recognition Pipeline for Speech-to-ISL."""
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        self.model_size = model_size
        self.device = device
        self.whisper_model = None
        _ensure_ffmpeg_on_path()

    def _get_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _get_model(self):
        """Lazy load Whisper model."""
        if self.whisper_model is None:
            _ensure_ffmpeg_on_path()
            try:
                import whisper
                device = self._get_device()
                logger.info(f"Loading Whisper model '{self.model_size}' on {device}...")
                self.whisper_model = whisper.load_model(self.model_size, device=device)
                logger.info("Whisper model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load Whisper model: {e}")
                raise RuntimeError(
                    f"Whisper model could not be initialized: {e}. "
                    "Ensure openai-whisper and imageio-ffmpeg are installed."
                )
        return self.whisper_model

    def transcribe_audio(self, audio_input: Union[str, bytes, BinaryIO, object]) -> Dict:
        """
        Transcribe audio input into text.
        Accepts:
            - str: Path to audio file on disk
            - bytes: Raw audio bytes
            - BinaryIO / UploadedFile / AudioInput buffer
        Returns:
            dict containing:
                "success": bool,
                "text": str,
                "language": str,
                "confidence": float,
                "error": Optional[str]
        """
        if audio_input is None:
            return {
                "success": False,
                "text": "",
                "language": "en",
                "confidence": 0.0,
                "error": "No audio input was provided."
            }

        temp_audio_path = None
        target_path = None

        try:
            # 1. Determine input source and resolve to file path
            if isinstance(audio_input, str):
                if not os.path.exists(audio_input):
                    return {
                        "success": False,
                        "text": "",
                        "language": "en",
                        "confidence": 0.0,
                        "error": f"Audio file not found: {audio_input}"
                    }
                if os.path.getsize(audio_input) == 0:
                    return {
                        "success": False,
                        "text": "",
                        "language": "en",
                        "confidence": 0.0,
                        "error": "Audio file is empty (0 bytes)."
                    }
                target_path = audio_input

            elif isinstance(audio_input, (bytes, bytearray)):
                if len(audio_input) == 0:
                    return {
                        "success": False,
                        "text": "",
                        "language": "en",
                        "confidence": 0.0,
                        "error": "Audio byte buffer is empty (0 bytes)."
                    }
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(audio_input)
                    temp_audio_path = tf.name
                target_path = temp_audio_path

            elif hasattr(audio_input, "read"):
                # Streamlit UploadedFile or st.audio_input
                file_bytes = audio_input.read()
                if not file_bytes or len(file_bytes) == 0:
                    return {
                        "success": False,
                        "text": "",
                        "language": "en",
                        "confidence": 0.0,
                        "error": "Uploaded audio stream contains no data (0 bytes)."
                    }
                # Preserve file extension if available
                ext = ".wav"
                if hasattr(audio_input, "name") and audio_input.name:
                    _, input_ext = os.path.splitext(audio_input.name)
                    if input_ext:
                        ext = input_ext.lower()

                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                    tf.write(file_bytes)
                    temp_audio_path = tf.name
                target_path = temp_audio_path

                # Reset stream position if possible
                if hasattr(audio_input, "seek"):
                    try:
                        audio_input.seek(0)
                    except Exception:
                        pass
            else:
                return {
                    "success": False,
                    "text": "",
                    "language": "en",
                    "confidence": 0.0,
                    "error": f"Unsupported audio input type: {type(audio_input)}"
                }

            # 2. Transcribe using Whisper
            model = self._get_model()
            device = self._get_device()
            use_fp16 = (device == "cuda")

            result = model.transcribe(
                target_path,
                language="en",
                fp16=use_fp16,
                temperature=0.0
            )

            transcribed_text = result.get("text", "").strip()

            return {
                "success": True,
                "text": transcribed_text,
                "language": result.get("language", "en"),
                "confidence": 0.95,
                "error": None
            }

        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}", exc_info=True)
            return {
                "success": False,
                "text": "",
                "language": "en",
                "confidence": 0.0,
                "error": f"Transcription error: {str(e)}"
            }

        finally:
            # Safely remove temporary file if created
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except Exception as e:
                    logger.warning(f"Failed to remove temporary audio file {temp_audio_path}: {e}")

