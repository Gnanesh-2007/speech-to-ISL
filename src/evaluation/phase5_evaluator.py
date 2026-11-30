"""
Phase 5 Comprehensive Evaluation Framework.
Provides rigorous, reproducible, leakage-free evaluation for English-to-ISL translation models:
- Exact Match Accuracy
- Per-example (Macro) and Corpus-level (Micro) Token Precision, Recall, F1
- Sentence BLEU (1, 2, 4) and ROUGE-L
- Semantic Domain Breakdown (10 categories)
- Sentence Length Breakdown (Short <= 4, Medium 5-7, Long >= 8 words)
- Degenerate Generation Diagnostics (Empty, Repetitive, Prefix-Dominated)
- Unified Side-by-Side Comparison between Neural Models and Rule-Based Baseline
"""

import os
import sys
import math
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter, defaultdict

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.evaluation.sequence_metrics import sentence_bleu, compute_rouge_l
from src.data.isl_grammar import rule_based_isl_gloss

def compute_example_token_prf(pred_tokens: List[str], ref_tokens: List[str]) -> Tuple[float, float, float]:
    """Compute per-example Token Precision, Recall, and F1."""
    if not pred_tokens and not ref_tokens:
        return 1.0, 1.0, 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0, 0.0, 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    intersection = 0
    for tok, count in pred_counts.items():
        intersection += min(count, ref_counts.get(tok, 0))

    precision = intersection / len(pred_tokens) if pred_tokens else 0.0
    recall = intersection / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def categorize_length(text: str) -> str:
    tokens = str(text).strip().split()
    if len(tokens) <= 4:
        return "Short (<=4 words)"
    elif len(tokens) <= 7:
        return "Medium (5-7 words)"
    else:
        return "Long (>=8 words)"

class Phase5Evaluator:
    """Rigorous evaluation suite for English-to-ISL models."""
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)

    def evaluate_predictions(self, 
                             df: pd.DataFrame, 
                             candidates: List[List[str]], 
                             system_name: str, 
                             split_name: str) -> Dict[str, Any]:
        """
        Evaluate candidate gloss sequences against ground-truth references in df.
        df must contain 'english_text', 'gloss_sequence', and 'category'.
        """
        assert len(df) == len(candidates), "Mismatch between dataframe rows and candidate predictions!"

        total = len(df)
        references = [str(g).strip().split() for g in df["gloss_sequence"]]
        source_texts = df["english_text"].tolist()
        categories = df["category"].tolist()

        exact_matches = 0
        precisions, recalls, f1s = [], [], []
        bleu1_list, bleu2_list, bleu4_list, rouge_list = [], [], [], []

        # Corpus/Micro accumulators
        corpus_common_tokens = 0
        corpus_pred_tokens = 0
        corpus_ref_tokens = 0

        # Diagnostics
        empty_count = 0
        repetitive_count = 0
        prefix_dominated_count = 0

        # Domain and Length breakdowns
        domain_records = defaultdict(list)
        length_records = defaultdict(list)

        detailed_rows = []

        for idx in range(total):
            cand = candidates[idx]
            ref = references[idx]
            src = source_texts[idx]
            cat = categories[idx]
            len_bucket = categorize_length(src)

            # Exact match
            is_em = (cand == ref)
            if is_em:
                exact_matches += 1

            # Per-example P/R/F1
            p, r, f1 = compute_example_token_prf(cand, ref)
            precisions.append(p)
            recalls.append(r)
            f1s.append(f1)

            # Corpus accumulators
            cand_counter = Counter(cand)
            ref_counter = Counter(ref)
            for tok, cnt in cand_counter.items():
                corpus_common_tokens += min(cnt, ref_counter.get(tok, 0))
            corpus_pred_tokens += len(cand)
            corpus_ref_tokens += len(ref)

            # BLEU & ROUGE
            b_scores = sentence_bleu(ref, cand)
            b1 = b_scores["bleu_1"]
            b2 = b_scores["bleu_2"]
            b4 = b_scores["bleu_4"]
            rg = compute_rouge_l(ref, cand)

            bleu1_list.append(b1)
            bleu2_list.append(b2)
            bleu4_list.append(b4)
            rouge_list.append(rg)

            # Degenerate behavior diagnostics
            if len(cand) == 0:
                empty_count += 1
            if len(cand) > 1 and len(set(cand)) <= len(cand) // 2:
                repetitive_count += 1
            # Spurious prefix: starts with MADAM, LISTEN, TELL, PLEASE, EXCUSE when reference does not
            if any(tok in ["MADAM", "LISTEN", "TELL", "PLEASE", "EXCUSE"] for tok in cand[:2]) and not any(tok in ["MADAM", "LISTEN", "TELL", "PLEASE", "EXCUSE"] for tok in ref[:2]):
                prefix_dominated_count += 1

            row_data = {
                "source": src,
                "reference": ref,
                "candidate": cand,
                "p": p, "r": r, "f1": f1,
                "b2": b2, "rouge": rg,
                "exact_match": is_em
            }
            domain_records[cat].append(row_data)
            length_records[len_bucket].append(row_data)

            detailed_rows.append({
                "index": idx,
                "english_text": src,
                "category": cat,
                "length_bucket": len_bucket,
                "reference_gloss": " ".join(ref),
                "predicted_gloss": " ".join(cand),
                "exact_match": is_em,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "bleu_2": round(b2, 4),
                "rouge_l": round(rg, 4)
            })

        # Micro P/R/F1
        micro_p = corpus_common_tokens / corpus_pred_tokens if corpus_pred_tokens > 0 else 0.0
        micro_r = corpus_common_tokens / corpus_ref_tokens if corpus_ref_tokens > 0 else 0.0
        micro_f1 = (2 * micro_p * micro_r) / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

        # Domain summary
        domain_summary = {}
        for d_cat, d_rows in domain_records.items():
            domain_summary[d_cat] = {
                "count": len(d_rows),
                "exact_match_pct": round(sum(1 for r in d_rows if r["exact_match"]) / len(d_rows) * 100, 2),
                "macro_token_f1": round(float(np.mean([r["f1"] for r in d_rows])), 4),
                "macro_precision": round(float(np.mean([r["p"] for r in d_rows])), 4),
                "macro_recall": round(float(np.mean([r["r"] for r in d_rows])), 4),
                "bleu_2": round(float(np.mean([r["b2"] for r in d_rows])), 4),
            }

        # Length summary
        length_summary = {}
        for l_cat, l_rows in length_records.items():
            length_summary[l_cat] = {
                "count": len(l_rows),
                "exact_match_pct": round(sum(1 for r in l_rows if r["exact_match"]) / len(l_rows) * 100, 2),
                "macro_token_f1": round(float(np.mean([r["f1"] for r in l_rows])), 4),
                "bleu_2": round(float(np.mean([r["b2"] for r in l_rows])), 4),
            }

        return {
            "system": system_name,
            "split": split_name,
            "samples": total,
            "exact_match_pct": round(exact_matches / total * 100, 2) if total > 0 else 0.0,
            "macro_token_precision": round(float(np.mean(precisions)), 4) if precisions else 0.0,
            "macro_token_recall": round(float(np.mean(recalls)), 4) if recalls else 0.0,
            "macro_token_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            "micro_token_precision": round(float(micro_p), 4),
            "micro_token_recall": round(float(micro_r), 4),
            "micro_token_f1": round(float(micro_f1), 4),
            "bleu_1": round(float(np.mean(bleu1_list)), 4) if bleu1_list else 0.0,
            "bleu_2": round(float(np.mean(bleu2_list)), 4) if bleu2_list else 0.0,
            "bleu_4": round(float(np.mean(bleu4_list)), 4) if bleu4_list else 0.0,
            "rouge_l": round(float(np.mean(rouge_list)), 4) if rouge_list else 0.0,
            "empty_outputs_pct": round(empty_count / total * 100, 2) if total > 0 else 0.0,
            "repetitive_outputs_pct": round(repetitive_count / total * 100, 2) if total > 0 else 0.0,
            "prefix_dominated_pct": round(prefix_dominated_count / total * 100, 2) if total > 0 else 0.0,
            "domain_breakdown": domain_summary,
            "length_breakdown": length_summary,
            "detailed_rows": detailed_rows
        }

    def evaluate_model_on_split(self, model: Any, df: pd.DataFrame, system_name: str, split_name: str) -> Dict[str, Any]:
        """Run inference using model.translate_tokens on all rows in df."""
        candidates = []
        for _, row in df.iterrows():
            text = str(row["english_text"])
            res = model.translate_tokens(text)
            candidates.append(res.get("gloss_sequence", []))
        return self.evaluate_predictions(df, candidates, system_name, split_name)

    def evaluate_rule_baseline_on_split(self, df: pd.DataFrame, split_name: str) -> Dict[str, Any]:
        """Run inference using rule_based_isl_gloss on all rows in df."""
        candidates = []
        for _, row in df.iterrows():
            text = str(row["english_text"])
            res = rule_based_isl_gloss(text)
            candidates.append(res)
        return self.evaluate_predictions(df, candidates, "Rule-Based ISL Grammar", split_name)

