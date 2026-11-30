import numpy as np
"""
Sequence translation evaluation metrics: BLEU (1, 2, 3, 4), ROUGE-L,
Exact Match, and Token Alignment Accuracy for ISL Glosses.
"""

import math
from typing import List, Dict

def compute_ngram_counts(tokens: List[str], n: int) -> Dict[str, int]:
    counts = {}
    for i in range(len(tokens) - n + 1):
        ng = " ".join(tokens[i:i + n])
        counts[ng] = counts.get(ng, 0) + 1
    return counts

def sentence_bleu(reference: List[str], candidate: List[str], max_n: int = 4) -> Dict[str, float]:
    """Calculate BLEU-1, BLEU-2, BLEU-3, BLEU-4 scores."""
    if not candidate or not reference:
        return {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0, "bleu": 0.0}

    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = compute_ngram_counts(reference, n)
        cand_ngrams = compute_ngram_counts(candidate, n)
        
        clipped_hits = 0
        total_cand_ngrams = max(len(candidate) - n + 1, 0)
        
        for ng, count in cand_ngrams.items():
            clipped_hits += min(count, ref_ngrams.get(ng, 0))
            
        p_n = clipped_hits / max(total_cand_ngrams, 1) if total_cand_ngrams > 0 else 0.0
        precisions.append(p_n)

    # Brevity Penalty
    ref_len = len(reference)
    cand_len = len(candidate)
    if cand_len > ref_len:
        bp = 1.0
    elif cand_len == 0:
        bp = 0.0
    else:
        bp = math.exp(1 - (ref_len / cand_len))

    # BLEU calculation
    b1 = bp * precisions[0]
    b2 = bp * math.sqrt(max(precisions[0] * precisions[1], 1e-12))
    b3 = bp * (max(precisions[0] * precisions[1] * precisions[2], 1e-12) ** (1/3))
    b4 = bp * (max(precisions[0] * precisions[1] * precisions[2] * precisions[3], 1e-12) ** (1/4))

    return {
        "bleu_1": round(float(b1), 4),
        "bleu_2": round(float(b2), 4),
        "bleu_3": round(float(b3), 4),
        "bleu_4": round(float(b4), 4),
        "bleu": round(float(b2), 4)
    }

def longest_common_subsequence(s1: List[str], s2: List[str]) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]

def compute_rouge_l(reference: List[str], candidate: List[str]) -> float:
    """Compute ROUGE-L F1 score based on Longest Common Subsequence."""
    if not reference or not candidate:
        return 0.0
    lcs = longest_common_subsequence(reference, candidate)
    r_lcs = lcs / len(reference)
    p_lcs = lcs / len(candidate)
    if p_lcs + r_lcs == 0:
        return 0.0
    f_lcs = (2 * p_lcs * r_lcs) / (p_lcs + r_lcs)
    return round(float(f_lcs), 4)

def evaluate_sequence_corpus(references: List[List[str]], candidates: List[List[str]]) -> Dict:
    """Evaluate entire corpus across BLEU, ROUGE-L, and Exact Match."""
    b1_list, b2_list, b4_list, rouge_list, exact_matches = [], [], [], [], []

    for ref, cand in zip(references, candidates):
        scores = sentence_bleu(ref, cand)
        b1_list.append(scores["bleu_1"])
        b2_list.append(scores["bleu_2"])
        b4_list.append(scores["bleu_4"])
        rouge_list.append(compute_rouge_l(ref, cand))
        exact_matches.append(1 if " ".join(ref) == " ".join(cand) else 0)

    return {
        "bleu_1": round(float(np.mean(b1_list)), 4) if b1_list else 0.0,
        "bleu_2": round(float(np.mean(b2_list)), 4) if b2_list else 0.0,
        "bleu_4": round(float(np.mean(b4_list)), 4) if b4_list else 0.0,
        "rouge_l": round(float(np.mean(rouge_list)), 4) if rouge_list else 0.0,
        "exact_match_accuracy": round(float(np.mean(exact_matches)), 4) if exact_matches else 0.0
    }
