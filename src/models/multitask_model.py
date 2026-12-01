"""
Model 4 — Multi-Task Combined System.
Unifies Contextual Transformer Representation with Joint Dual Heads:
1. Semantic Concept Classification Head
2. ISL Gloss Sequence Translation Head
"""

import numpy as np
import pickle
import os
from typing import List, Dict, Tuple
from src.models.transformer_classifier import TransformerClassifier
from src.models.sequence_model import Seq2SeqGlossTranslator
from src.data.dataset_seed import SEMANTIC_CATEGORIES
from src.data.isl_grammar import rule_based_isl_gloss

class MultiTaskISLSystem:
    """Joint Multi-Task Learning System for Semantic Understanding + Gloss Generation."""
    def __init__(self, embed_dim: int = 64, num_classes: int = len(SEMANTIC_CATEGORIES)):
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.classifier = TransformerClassifier(embed_dim=embed_dim, num_classes=num_classes)
        self.translator = Seq2SeqGlossTranslator(embed_dim=embed_dim)
        self.pytorch_model = None
        self._load_pytorch_model()

    def _load_pytorch_model(self):
        """Attempt to load trained PyTorch sequence model (preferring ISLTranslate 31k checkpoint)."""
        candidate_paths = [
            os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "isltranslate_bilstm_best.pt"),
            "checkpoints/isltranslate_bilstm_best.pt",
            os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "pytorch_seq2seq_group_aware.pt"),
            "checkpoints/pytorch_seq2seq_group_aware.pt",
            os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "pytorch_seq2seq.pt"),
            "checkpoints/pytorch_seq2seq.pt"
        ]
        for pt_path in candidate_paths:
            if os.path.exists(pt_path):
                try:
                    from src.models.pytorch_seq2seq import PyTorchSeq2Seq
                    self.pytorch_model = PyTorchSeq2Seq.load(pt_path)
                    return
                except Exception:
                    continue
        self.pytorch_model = None

    def train(self, texts: List[str], categories: List[str], gloss_sequences: List[str], epochs: int = 45, lr: float = 0.02) -> Dict:
        cls_results = self.classifier.train(texts, categories, epochs=epochs, lr=lr)
        seq_results = self.translator.train(texts, gloss_sequences, epochs=epochs, lr=lr)
        combined_loss = 0.4 * cls_results["final_loss"] + 0.6 * seq_results["final_loss"]
        return {
            "combined_loss": combined_loss,
            "classification_loss": cls_results["final_loss"],
            "sequence_loss": seq_results["final_loss"]
        }

    def predict_full(self, text: str, mode: str = "hybrid") -> Dict:
        """Run complete joint inference pipeline on an English sentence."""
        cls_out = self.classifier.predict([text])[0]
        rule_seq = rule_based_isl_gloss(text)

        # 1. Neural Prediction
        neural_seq = []
        neural_conf = 0.0
        if self.pytorch_model is not None:
            n_res = self.pytorch_model.translate_tokens(text)
            neural_seq = n_res.get("gloss_sequence", [])
            neural_conf = n_res.get("confidence", 0.0)
        elif self.translator.W_src_emb is not None:
            neural_seq = self.translator.translate(text)
            neural_conf = 0.5 if neural_seq else 0.0
        else:
            neural_seq = []
            neural_conf = 0.0

        # 2. Transparent Source Determination
        has_valid_neural = len(neural_seq) > 0 and len(set(neural_seq)) >= 1
        text_words = set(text.upper().replace("?", "").replace("!", "").replace(".", "").split())
        rule_set = set(rule_seq)
        neural_set = set(neural_seq)
        overlap = neural_set.intersection(rule_set).union(neural_set.intersection(text_words))

        if mode == "neural":
            primary_seq = neural_seq if has_valid_neural else []
            translation_source = "neural"
        elif mode == "rule_based":
            primary_seq = rule_seq
            translation_source = "rule_based"
        else:  # hybrid mode
            if has_valid_neural and len(overlap) > 0:
                primary_seq = neural_seq
                translation_source = "neural"
            else:
                primary_seq = rule_seq
                translation_source = "rule_based_fallback"

        return {
            "input_text": text,
            "semantic_category": cls_out["category"],
            "confidence": cls_out["confidence"],
            "all_category_probs": cls_out["all_probs"],
            "gloss_sequence": primary_seq,
            "neural_gloss_sequence": neural_seq,
            "neural_confidence": neural_conf,
            "rule_gloss_sequence": rule_seq,
            "translation_source": translation_source,
            "model_type": "PyTorch Neural Seq2Seq + Multi-Task Transformer"
        }

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # Avoid pickling pytorch_model inside numpy pickle
        pt_model = self.pytorch_model
        self.pytorch_model = None
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        self.pytorch_model = pt_model

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "rb") as f:
            obj = pickle.load(f)
        obj._load_pytorch_model()
        return obj

