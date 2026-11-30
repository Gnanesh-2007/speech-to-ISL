"""
Test Suite for Phase 1: Real Speech Input & Whisper Integration.
Tests:
1. Typed English input processing
2. Valid audio file transcription (WAV / MP3) with genuine Whisper STT
3. Audio stream / bytes buffer (simulating Streamlit UploadedFile and mic recordings)
4. Empty audio (0 bytes) handling
5. Invalid / corrupted audio handling
6. End-to-end transcription-to-translation workflow
"""

import os
import sys
import io
import tempfile
import unittest

# Add project root to sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.speech.whisper_pipeline import SpeechRecognitionPipeline
from src.inference.pipeline import SpeechToISLPipeline

class TestPhase1SpeechInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stt = SpeechRecognitionPipeline(model_size="base")
        cls.pipeline = SpeechToISLPipeline()
        cls.sample_path = os.path.join(_project_root, "data", "samples", "where_is_the_library.mp3")

    def test_01_typed_english_input(self):
        """Verify typed text processes cleanly through pipeline."""
        text = "Where is the library?"
        result = self.pipeline.process(text, is_audio=False)
        self.assertTrue(result["success"], "Typed input should succeed")
        self.assertEqual(result["raw_input"], text)
        self.assertEqual(result["semantic_category"], "LOCATION")
        self.assertIn("LIBRARY", result["gloss_sequence"])
        self.assertIn("WHERE", result["gloss_sequence"])
        self.assertGreaterEqual(len(result["signs_timeline"]), 2)

    def test_02_valid_audio_file_transcription(self):
        """Verify real audio file transcription with genuine Whisper."""
        self.assertTrue(os.path.exists(self.sample_path), f"Sample audio missing at {self.sample_path}")
        result = self.stt.transcribe_audio(self.sample_path)
        self.assertTrue(result["success"], f"Transcription should succeed: {result.get('error')}")
        self.assertIn("library", result["text"].lower())
        self.assertEqual(result["language"], "en")
        self.assertIsNone(result["error"])

    def test_03_audio_bytes_and_buffer(self):
        """Verify transcribing from in-memory bytes and BytesIO (simulating mic / uploaded file)."""
        with open(self.sample_path, "rb") as f:
            audio_bytes = f.read()

        # Test raw bytes
        result_bytes = self.stt.transcribe_audio(audio_bytes)
        self.assertTrue(result_bytes["success"])
        self.assertIn("library", result_bytes["text"].lower())

        # Test BytesIO stream with name attribute
        bio = io.BytesIO(audio_bytes)
        bio.name = "sample.mp3"
        result_stream = self.stt.transcribe_audio(bio)
        self.assertTrue(result_stream["success"])
        self.assertIn("library", result_stream["text"].lower())

    def test_04_empty_audio_handling(self):
        """Verify empty audio (0 bytes) returns a clear error and never substitutes a mock sentence."""
        # Empty file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            empty_path = tf.name

        try:
            res_file = self.stt.transcribe_audio(empty_path)
            self.assertFalse(res_file["success"])
            self.assertIn("empty", res_file["error"].lower())

            # Empty bytes
            res_bytes = self.stt.transcribe_audio(b"")
            self.assertFalse(res_bytes["success"])
            self.assertIn("empty", res_bytes["error"].lower())

            # Empty stream
            empty_bio = io.BytesIO(b"")
            empty_bio.name = "empty.wav"
            res_bio = self.stt.transcribe_audio(empty_bio)
            self.assertFalse(res_bio["success"])
            self.assertIn("no data", res_bio["error"].lower())

            # Pipeline level
            pipe_res = self.pipeline.process(empty_bio, is_audio=True)
            self.assertFalse(pipe_res["success"])
            self.assertIsNotNone(pipe_res["error"])
            self.assertEqual(pipe_res["raw_input"], "")
        finally:
            if os.path.exists(empty_path):
                os.remove(empty_path)

    def test_05_invalid_corrupted_audio(self):
        """Verify corrupted garbage bytes fail gracefully without crash or silent mock substitution."""
        garbage_bytes = b"NOT_A_VALID_AUDIO_HEADER_1234567890" * 20
        res = self.stt.transcribe_audio(garbage_bytes)
        self.assertFalse(res["success"])
        self.assertIsNotNone(res["error"])
        self.assertNotIn("Where is the library?", res["text"])

    def test_06_complete_audio_to_translation_workflow(self):
        """Verify end-to-end workflow: Audio file -> Whisper STT -> Clean text -> DL -> ISL Gloss -> Timeline."""
        result = self.pipeline.process(self.sample_path, is_audio=True)
        self.assertTrue(result["success"], f"Pipeline should succeed: {result.get('error')}")
        self.assertIn("library", result["raw_input"].lower())
        self.assertEqual(result["semantic_category"], "LOCATION")
        self.assertIn("LIBRARY", result["gloss_sequence"])
        self.assertIn("WHERE", result["gloss_sequence"])
        self.assertGreaterEqual(len(result["signs_timeline"]), 1)
        # Verify first sign has lexicon metadata
        first_sign = result["signs_timeline"][0]
        self.assertIn("handshape", first_sign)
        self.assertIn("location", first_sign)
        self.assertIn("description", first_sign)

if __name__ == "__main__":
    unittest.main()
