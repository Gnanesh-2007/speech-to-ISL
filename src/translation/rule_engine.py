"""
Rule-Based Translation Engine for Indian Sign Language (ISL).
Re-exports and wraps the linguistic grammar converter defined in src.data.isl_grammar.
Maintained by: Member 1 (Dataset Engineering and Rule-Based ISL Translation).
"""

from typing import List, Dict, Optional
from src.data.isl_grammar import (
    ENGLISH_STOPWORDS_ISL,
    PRONOUN_MAP,
    QUESTION_WORDS,
    KEYWORD_MAPPINGS,
    clean_english_text,
    rule_based_isl_gloss,
)

class ISLRuleEngine:
    """
    Object-oriented wrapper around ISL linguistic transformation rules.
    Converts English text (SVO syntax) into ISL glosses (SOV / Topic-Comment syntax).
    """

    def __init__(self):
        self.stopwords = ENGLISH_STOPWORDS_ISL
        self.pronoun_map = PRONOUN_MAP
        self.question_words = QUESTION_WORDS
        self.keyword_mappings = KEYWORD_MAPPINGS

    def clean_text(self, text: str) -> str:
        """Clean and normalize raw spoken English text."""
        return clean_english_text(text)

    def translate(self, text: str) -> List[str]:
        """Convert English sentence to ordered ISL gloss tokens."""
        return rule_based_isl_gloss(text)

__all__ = [
    "ENGLISH_STOPWORDS_ISL",
    "PRONOUN_MAP",
    "QUESTION_WORDS",
    "KEYWORD_MAPPINGS",
    "clean_english_text",
    "rule_based_isl_gloss",
    "ISLRuleEngine",
]
