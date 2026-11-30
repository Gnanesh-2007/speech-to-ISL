"""
Phase 5 Test Suite: Dataset Integrity, Evaluation Rigor, and Model Attribution.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.dataset_seed import SEMANTIC_CATEGORIES
from src.evaluation.phase5_evaluator import compute_example_token_prf, Phase5Evaluator, categorize_length
from src.models.multitask_model import MultiTaskISLSystem
from src.models.pytorch_seq2seq import PyTorchSeq2Seq
from src.data.isl_grammar import rule_based_isl_gloss

class TestPhase5Integrity:

    def test_01_group_split_zero_leakage(self):
        """Verify strict seed-level and sentence-level group isolation in group-aware splits."""
        train_path = os.path.join(_project_root, "data", "processed_group_aware", "group_train.csv")
        val_path = os.path.join(_project_root, "data", "processed_group_aware", "group_val.csv")
        test_path = os.path.join(_project_root, "data", "processed_group_aware", "group_test.csv")
        unseen_path = os.path.join(_project_root, "data", "processed_group_aware", "group_unseen.csv")

        assert os.path.exists(train_path), "group_train.csv not found!"
        assert os.path.exists(val_path), "group_val.csv not found!"
        assert os.path.exists(test_path), "group_test.csv not found!"
        assert os.path.exists(unseen_path), "group_unseen.csv not found!"

        df_train = pd.read_csv(train_path)
        df_val = pd.read_csv(val_path)
        df_test = pd.read_csv(test_path)
        df_unseen = pd.read_csv(unseen_path)

        train_seeds = set(df_train["seed_id"])
        val_seeds = set(df_val["seed_id"])
        test_seeds = set(df_test["seed_id"])
        unseen_seeds = set(df_unseen["seed_id"])

        # Zero seed leakage
        assert len(train_seeds.intersection(val_seeds)) == 0, f"Leakage: {train_seeds.intersection(val_seeds)}"
        assert len(train_seeds.intersection(test_seeds)) == 0, f"Leakage: {train_seeds.intersection(test_seeds)}"
        assert len(val_seeds.intersection(test_seeds)) == 0, f"Leakage: {val_seeds.intersection(test_seeds)}"
        assert len(train_seeds.intersection(unseen_seeds)) == 0, f"Leakage: {train_seeds.intersection(unseen_seeds)}"

        # Zero English text leakage
        train_eng = set(df_train["english_text"].str.lower().str.strip())
        val_eng = set(df_val["english_text"].str.lower().str.strip())
        test_eng = set(df_test["english_text"].str.lower().str.strip())
        unseen_eng = set(df_unseen["english_text"].str.lower().str.strip())

        assert len(train_eng.intersection(val_eng)) == 0
        assert len(train_eng.intersection(test_eng)) == 0
        assert len(train_eng.intersection(unseen_eng)) == 0

    def test_02_metric_computation_mathematical_correctness(self):
        """Verify token precision, recall, and F1 calculations against hand-crafted ground truth."""
        # Case 1: Perfect match
        p, r, f1 = compute_example_token_prf(["A", "B"], ["A", "B"])
        assert p == 1.0 and r == 1.0 and f1 == 1.0

        # Case 2: Partial overlap
        # Pred: [A, B, C], Ref: [B, C, D] -> Intersection: 2
        p, r, f1 = compute_example_token_prf(["A", "B", "C"], ["B", "C", "D"])
        assert abs(p - 2/3) < 1e-6
        assert abs(r - 2/3) < 1e-6
        assert abs(f1 - 2/3) < 1e-6

        # Case 3: Complete disjoint
        p, r, f1 = compute_example_token_prf(["A", "B"], ["C", "D"])
        assert p == 0.0 and r == 0.0 and f1 == 0.0

        # Case 4: Empty prediction
        p, r, f1 = compute_example_token_prf([], ["A", "B"])
        assert p == 0.0 and r == 0.0 and f1 == 0.0

        # Case 5: Both empty
        p, r, f1 = compute_example_token_prf([], [])
        assert p == 1.0 and r == 1.0 and f1 == 1.0

    def test_03_inference_isolation_no_ground_truth_leakage(self):
        """Verify inference routines only accept source text without ground-truth targets."""
        ckpt_path = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq_group_aware.pt")
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq.pt")

        model = PyTorchSeq2Seq.load(ckpt_path)
        import inspect
        sig = inspect.signature(model.translate_tokens)
        params = list(sig.parameters.keys())

        # Signature must ONLY take src_text and max_len, never reference or target tokens
        assert "src_text" in params
        assert "target" not in params
        assert "tgt" not in params
        assert "reference" not in params
        assert "ground_truth" not in params

        # Run translation
        res = model.translate_tokens("Where is the hospital?")
        assert isinstance(res, dict)
        assert "gloss_sequence" in res
        assert "confidence" in res
        assert isinstance(res["gloss_sequence"], list)

    def test_04_translation_source_attribution(self):
        """Verify transparent and honest attribution of translation source."""
        system = MultiTaskISLSystem()

        # 1. Force neural mode
        res_neural = system.predict_full("Where is the library?", mode="neural")
        assert res_neural["translation_source"] == "neural"

        # 2. Force rule-based mode
        res_rule = system.predict_full("Where is the library?", mode="rule_based")
        assert res_rule["translation_source"] == "rule_based"

        # 3. Hybrid mode with completely out-of-vocabulary nonsensical words
        res_oov = system.predict_full("Xylophone zebra quantum astronaut pterodactyl.", mode="hybrid")
        # In hybrid mode with non-overlapping gibberish, system must fall back or attribute correctly
        assert res_oov["translation_source"] in ["rule_based_fallback", "neural"]
        assert "neural_gloss_sequence" in res_oov
        assert "rule_gloss_sequence" in res_oov

    def test_05_degenerate_and_empty_input_handling(self):
        """Verify graceful handling of empty, whitespace, and special characters."""
        system = MultiTaskISLSystem()

        empty_cases = ["", "   ", " \t \n ", "???!!!..."]
        for case in empty_cases:
            res = system.predict_full(case)
            assert isinstance(res, dict)
            assert isinstance(res["gloss_sequence"], list)
            assert not res.get("is_crash", False)

    def test_06_evaluator_domain_and_length_breakdown(self):
        """Verify Phase5Evaluator produces correct category and length aggregations."""
        evaluator = Phase5Evaluator()
        toy_df = pd.DataFrame([
            {"english_text": "Hello friend.", "category": "GREETING", "gloss_sequence": "HELLO FRIEND"},
            {"english_text": "Where is the library right now?", "category": "LOCATION", "gloss_sequence": "LIBRARY WHERE"},
            {"english_text": "I need help finding my classroom in the college campus building today.", "category": "EDUCATION", "gloss_sequence": "CLASSROOM HELP NEED"}
        ])
        candidates = [
            ["HELLO", "FRIEND"],
            ["LIBRARY", "WHERE"],
            ["HELP", "NEED"]
        ]

        report = evaluator.evaluate_predictions(toy_df, candidates, "Toy System", "Toy Split")
        assert report["samples"] == 3
        assert report["exact_match_pct"] == pytest.approx(66.67, 0.1)
        assert len(report["domain_breakdown"]) == 3
        assert "GREETING" in report["domain_breakdown"]
        assert "LOCATION" in report["domain_breakdown"]
        assert "EDUCATION" in report["domain_breakdown"]

        assert "Short (<=4 words)" in report["length_breakdown"]
        assert "Medium (5-7 words)" in report["length_breakdown"]
        assert "Long (>=8 words)" in report["length_breakdown"]
