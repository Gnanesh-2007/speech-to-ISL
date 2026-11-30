"""
Phase 6 Regression Test Suite: Generalization, Baselines, and Seed Allocation Audit.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.dataset_seed import RAW_DATA_SAMPLES, SEMANTIC_CATEGORIES
from src.models.frequency_and_copy_baselines import CopyBaseline, FrequencyBaseline
from src.models.pytorch_seq2seq import PyTorchSeq2Seq
from src.evaluation.phase5_evaluator import compute_example_token_prf

class TestPhase6Generalization:

    def test_01_all_118_seeds_documented_and_accounted_for(self):
        """Verify that exactly 118 unique seeds exist and all have documented categories."""
        assert len(RAW_DATA_SAMPLES) == 118
        seed_ids = [s["id"] for s in RAW_DATA_SAMPLES]
        assert len(seed_ids) == len(set(seed_ids)), "Duplicate seed IDs in RAW_DATA_SAMPLES!"

        categories = set(s["category"] for s in RAW_DATA_SAMPLES)
        assert len(categories) == 10
        for cat in categories:
            assert cat in SEMANTIC_CATEGORIES

    def test_02_baselines_correctness(self):
        """Verify CopyBaseline and FrequencyBaseline behave deterministically."""
        cb = CopyBaseline(filter_stopwords=True)
        res = cb.translate("Where is the hospital today?")
        # stopwords 'where', 'is', 'the' filtered -> remaining: 'hospital', 'today'
        assert "HOSPITAL" in res
        assert "TODAY" in res

        fb = FrequencyBaseline(top_k=2)
        fb.fit(["HELLO GOOD MORNING", "HELLO FRIEND", "WHERE LIBRARY"])
        f_res = fb.translate("Any input text")
        assert f_res == ["HELLO", "GOOD"] or "HELLO" in f_res

    def test_03_split_discrepancy_overlap_verification(self):
        """Mathematically verify the seed overlap that created the 77.5% vs 0% evaluation discrepancy."""
        leg_test_df = pd.read_csv(os.path.join(_project_root, "data", "processed", "test.csv"))
        leg_train_df = pd.read_csv(os.path.join(_project_root, "data", "processed", "train.csv"))
        grp_train_df = pd.read_csv(os.path.join(_project_root, "data", "processed_group_aware", "group_train.csv"))
        grp_test_df = pd.read_csv(os.path.join(_project_root, "data", "processed_group_aware", "group_test.csv"))
        grp_unseen_df = pd.read_csv(os.path.join(_project_root, "data", "processed_group_aware", "group_unseen.csv"))

        leg_test_seeds = set(leg_test_df["sample_id"].apply(lambda s: s.split("_")[0]))
        grp_train_seeds = set(grp_train_df["seed_id"])
        leg_train_seeds = set(leg_train_df["sample_id"].apply(lambda s: s.split("_")[0]))
        grp_test_seeds = set(grp_test_df["seed_id"])
        grp_unseen_seeds = set(grp_unseen_df["seed_id"])

        # 1. 9 out of 10 legacy test seeds are in group_train (proves 90% sample leakage for group checkpoint on legacy test)
        assert len(leg_test_seeds.intersection(grp_train_seeds)) == 9

        # 2. 13 out of 17 group test seeds are in legacy train (proves 76.5% sample leakage for legacy checkpoint on group test)
        assert len(grp_test_seeds.intersection(leg_train_seeds)) == 13

        # 3. 0 unseen seeds are in either train set (proves true zero leakage on unseen test)
        assert len(grp_unseen_seeds.intersection(leg_train_seeds)) == 0
        assert len(grp_unseen_seeds.intersection(grp_train_seeds)) == 0

    def test_04_metric_math_reproducibility(self):
        """Verify token metric precision, recall, and F1 calculation against known hand-computed cases."""
        # Exact match
        p, r, f1 = compute_example_token_prf(["A", "B", "C"], ["A", "B", "C"])
        assert p == 1.0 and r == 1.0 and f1 == 1.0

        # Partial overlap (2 common tokens)
        p, r, f1 = compute_example_token_prf(["A", "B", "D"], ["A", "B", "C"])
        assert p == pytest.approx(2/3)
        assert r == pytest.approx(2/3)
        assert f1 == pytest.approx(2/3)

        # Disjoint
        p, r, f1 = compute_example_token_prf(["X", "Y"], ["A", "B"])
        assert p == 0.0 and r == 0.0 and f1 == 0.0

    def test_05_research_checkpoint_inference_validity(self):
        """Verify research checkpoint loads and produces structured translation output."""
        res_ckpt = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq_research.pt")
        assert os.path.exists(res_ckpt), "pytorch_seq2seq_research.pt not found!"

        model = PyTorchSeq2Seq.load(res_ckpt)
        res = model.translate_tokens("where is the library")
        assert isinstance(res, dict)
        assert "gloss_sequence" in res
        assert "confidence" in res
        assert isinstance(res["gloss_sequence"], list)

    def test_06_inspectable_predictions_file_integrity(self):
        """Verify that inspectable prediction tables exist and contain required columns."""
        out_dir = os.path.join(_project_root, "results", "phase6_audit")
        expected_files = [
            "inspectable_predictions_legacy_test.csv",
            "inspectable_predictions_group_test.csv",
            "inspectable_predictions_group_roots.csv",
            "inspectable_predictions_unseen_test.csv"
        ]
        for f in expected_files:
            p = os.path.join(out_dir, f)
            assert os.path.exists(p), f"Missing {f} in {out_dir}"
            df = pd.read_csv(p)
            assert len(df) >= 17
            assert "english_input" in df.columns
            assert "reference_gloss" in df.columns
            assert "neural_legacy_pred" in df.columns
            assert "neural_group_pred" in df.columns
            assert "rule_based_pred" in df.columns
