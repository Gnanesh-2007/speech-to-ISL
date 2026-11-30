"""
Baseline Models for English-to-ISL Translation Evaluation:
1. CopyBaseline: Case-normalized stopword-filtered verbatim entity pass-through.
2. FrequencyBaseline: Top-K majority unigram frequency sequence.
"""

from typing import List, Dict
import pandas as pd
from collections import Counter
from src.data.isl_grammar import clean_english_text

STOP_WORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above", "below",
    "from", "up", "down", "in", "out", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "don", "should", "now"
}

class CopyBaseline:
    """Verbatim word-copy baseline filtering common English stopwords."""
    def __init__(self, filter_stopwords: bool = True):
        self.filter_stopwords = filter_stopwords

    def translate(self, text: str) -> List[str]:
        cleaned = clean_english_text(text).lower()
        tokens = cleaned.split()
        if self.filter_stopwords:
            glosses = [t.upper() for t in tokens if t not in STOP_WORDS]
        else:
            glosses = [t.upper() for t in tokens]
        return glosses if glosses else [t.upper() for t in tokens]

    def translate_tokens(self, text: str) -> Dict:
        glosses = self.translate(text)
        return {"gloss_sequence": glosses, "confidence": 0.5}

class FrequencyBaseline:
    """Majority unigram frequency baseline derived from training target glosses."""
    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self.majority_sequence = []

    def fit(self, training_gloss_sequences: List[str]):
        token_counter = Counter()
        for seq in training_gloss_sequences:
            for tok in str(seq).split():
                token_counter[tok] += 1
        most_common = [tok for tok, _ in token_counter.most_common(self.top_k)]
        self.majority_sequence = most_common

    def translate(self, text: str) -> List[str]:
        return list(self.majority_sequence)

    def translate_tokens(self, text: str) -> Dict:
        return {"gloss_sequence": self.translate(text), "confidence": 0.2}
