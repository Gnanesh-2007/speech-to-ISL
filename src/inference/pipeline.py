"""
End-to-End Inference Pipeline for Speech-to-ISL.
Accepts spoken audio (or text), performs STT -> DL Semantic Understanding ->
ISL Gloss Sequence -> Sign Visualization & Avatar Timeline.
"""

import os
import json
from typing import Dict, List, Optional
from src.speech.whisper_pipeline import SpeechRecognitionPipeline
from src.models.multitask_model import MultiTaskISLSystem
from src.models.baseline import BaselineClassifier
from src.models.transformer_classifier import TransformerClassifier
from src.data.isl_grammar import clean_english_text

class SpeechToISLPipeline:
    """Unified Full Pipeline orchestrator."""
    def __init__(self, checkpoint_path: str = "checkpoints/multitask_model.pkl"):
        self.stt = SpeechRecognitionPipeline()
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.lexicon = {}
        self.gestures_map = {}
        self._load_lexicon()
        self._load_gestures()
        self._load_model()

    def _load_lexicon(self):
        lex_path = "data/lexicon/isl_dictionary.json"
        if os.path.exists(lex_path):
            with open(lex_path, "r", encoding="utf-8") as f:
                self.lexicon = json.load(f)

    def _load_gestures(self):
        gest_path = "avatar/gestures_map.json"
        if os.path.exists(gest_path):
            with open(gest_path, "r", encoding="utf-8") as f:
                self.gestures_map = json.load(f)

    def _load_model(self):
        if os.path.exists(self.checkpoint_path):
            try:
                self.model = MultiTaskISLSystem.load(self.checkpoint_path)
                return
            except Exception:
                pass
        self.model = MultiTaskISLSystem()

    def process(self, audio_or_text, is_audio: bool = False) -> Dict:
        """
        Execute end-to-end pipeline:
        1. Speech Recognition (Whisper)
        2. Text Preprocessing & Cleaning
        3. Deep Learning Prediction (Semantic Category + ISL Gloss Sequence)
        4. Sign Representation & Animation Schedule
        """
        # Step 1: Speech to Text
        stt_language = "en"
        if is_audio:
            stt_result = self.stt.transcribe_audio(audio_or_text)
            if not stt_result.get("success", False):
                return {
                    "success": False,
                    "error": stt_result.get("error", "Audio transcription failed."),
                    "raw_input": "",
                    "cleaned_text": "",
                    "stt_confidence": 0.0,
                    "stt_language": "unknown",
                    "semantic_category": "NONE",
                    "model_confidence": 0.0,
                    "all_category_probs": {},
                    "gloss_sequence": [],
                    "signs_timeline": []
                }

            raw_text = stt_result.get("text", "").strip()
            stt_confidence = stt_result.get("confidence", 0.95)
            stt_language = stt_result.get("language", "en")

            if not raw_text:
                return {
                    "success": False,
                    "error": "No audible speech was recognized in the audio input.",
                    "raw_input": "",
                    "cleaned_text": "",
                    "stt_confidence": 0.0,
                    "stt_language": stt_language,
                    "semantic_category": "NONE",
                    "model_confidence": 0.0,
                    "all_category_probs": {},
                    "gloss_sequence": [],
                    "signs_timeline": []
                }
        else:
            raw_text = str(audio_or_text).strip()
            stt_confidence = 1.0

            if not raw_text:
                return {
                    "success": False,
                    "error": "Input English text is empty.",
                    "raw_input": "",
                    "cleaned_text": "",
                    "stt_confidence": 0.0,
                    "stt_language": "en",
                    "semantic_category": "NONE",
                    "model_confidence": 0.0,
                    "all_category_probs": {},
                    "gloss_sequence": [],
                    "signs_timeline": []
                }

        # Step 2: Clean text
        cleaned_text = clean_english_text(raw_text)

        # Step 3: Deep Learning Inference
        dl_output = self.model.predict_full(cleaned_text)

        # Step 4: Sign Presentation Mapping
        glosses = dl_output["gloss_sequence"]
        signs_timeline = []
        unsupported_vocab = []
        unvalidated_anims = []

        for idx, g in enumerate(glosses):
            in_lexicon = g in self.lexicon
            if not in_lexicon:
                unsupported_vocab.append(g)

            anim_data = self.gestures_map.get(g, {})
            has_validated_anim = anim_data.get("is_validated", False)
            if not has_validated_anim:
                unvalidated_anims.append(g)

            info = self.lexicon.get(g, {
                "category": "FINGERSPELLING" if not in_lexicon else "GENERAL",
                "handshape": "fingerspelling_alphabet" if not in_lexicon else "open_hand",
                "location": "chest_neutral",
                "movement": "fingerspell_word" if not in_lexicon else "neutral",
                "two_handed": False,
                "description": f"Fingerspelling word: {g}" if not in_lexicon else f"Sign representation for {g}"
            })

            signs_timeline.append({
                "step": idx + 1,
                "gloss": g,
                "category": info.get("category", "GENERAL"),
                "handshape": info.get("handshape", "open_hand"),
                "location": info.get("location", "chest"),
                "movement": info.get("movement", "neutral"),
                "in_lexicon": in_lexicon,
                "has_validated_anim": has_validated_anim,
                "description": info.get("description", f"Sign representation for {g}")
            })

        return {
            "success": True,
            "error": None,
            "raw_input": raw_text,
            "cleaned_text": cleaned_text,
            "stt_confidence": stt_confidence,
            "stt_language": stt_language,
            "semantic_category": dl_output["semantic_category"],
            "model_confidence": dl_output["confidence"],
            "all_category_probs": dl_output["all_category_probs"],
            "gloss_sequence": glosses,
            "neural_gloss_sequence": dl_output.get("neural_gloss_sequence", []),
            "neural_confidence": dl_output.get("neural_confidence", 0.0),
            "rule_gloss_sequence": dl_output.get("rule_gloss_sequence", []),
            "translation_source": dl_output.get("translation_source", "neural"),
            "unsupported_vocabulary": unsupported_vocab,
            "unvalidated_animations": unvalidated_anims,
            "signs_timeline": signs_timeline
        }
