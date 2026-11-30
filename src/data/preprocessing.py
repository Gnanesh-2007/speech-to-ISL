"""
Dataset preprocessing, synthetic augmentation, and dataset splitting pipeline.
Generates train.csv, validation.csv, test.csv, and unseen_test.csv with 1,500+ samples.
"""

import os
import re
import random
import pandas as pd
from typing import List, Dict, Tuple
from src.data.dataset_seed import RAW_DATA_SAMPLES, SEMANTIC_CATEGORIES
from src.data.isl_grammar import clean_english_text, rule_based_isl_gloss

# Extensive variation templates for augmenting dataset
PREFIX_VARIATIONS = [
    "",
    "Excuse me, ",
    "Hello, ",
    "Sir, ",
    "Madam, ",
    "Please tell me, ",
    "Can you tell me, ",
    "Could you tell me, ",
    "I would like to ask, ",
    "Do you know, ",
    "Kindly inform me, ",
    "May I ask, ",
    "Pardon me, ",
    "Quick question, ",
    "Hey friend, ",
    "Listen, "
]

SUFFIX_VARIATIONS = [
    "",
    " please.",
    " right now.",
    " thank you.",
    " if possible.",
    " as soon as possible.",
    " urgently.",
    " immediately.",
    " if you don't mind.",
    " today.",
    " kindly."
]

PRONOUN_VARIATIONS = [
    ("I need", "I really need"),
    ("I want", "I would like"),
    ("Where is", "Could you show where is"),
    ("Can you", "Could you please"),
    ("What is", "Please tell me what is"),
    ("help", "assist"),
    ("doctor", "physician"),
    ("student", "learner"),
    ("teacher", "professor"),
    ("food", "meal")
]

def augment_sample(sample: Dict) -> List[Dict]:
    """Create rich realistic paraphrases and variations of an input sample."""
    augmented = []
    base_text = clean_english_text(sample["english"])
    base_gloss = sample["gloss"]
    category = sample["category"]
    speaker = sample["speaker"]
    split = sample["split"]

    # Original
    augmented.append({
        "sample_id": f"{sample['id']}_orig",
        "speaker_id": speaker,
        "category": category,
        "english_text": sample["english"],
        "cleaned_text": base_text,
        "gloss_sequence": base_gloss,
        "split": split
    })

    if split == "unseen":
        return augmented

    # Augmentations across prefixes and suffixes
    aug_idx = 0
    for p_idx, prefix in enumerate(PREFIX_VARIATIONS):
        for s_idx, suffix in enumerate(SUFFIX_VARIATIONS[:6]):
            if prefix == "" and suffix == "":
                continue
            
            # Apply subset to keep balance
            if (p_idx + s_idx) % 2 == 0 or split == "train":
                var_text = f"{prefix}{sample['english'].rstrip('.')}{suffix}".strip()
                cleaned = clean_english_text(var_text)
                if "WHERE" in base_gloss or "WHAT" in base_gloss:
                    rule_res = rule_based_isl_gloss(cleaned)
                    gloss = " ".join(rule_res) if isinstance(rule_res, (list, tuple)) else str(rule_res)
                else:
                    gloss = " ".join(base_gloss) if isinstance(base_gloss, (list, tuple)) else str(base_gloss)
                
                augmented.append({
                    "sample_id": f"{sample['id']}_aug_{aug_idx}",
                    "speaker_id": f"SPK_{chr(65 + (aug_idx % 6))}",
                    "category": category,
                    "english_text": var_text,
                    "cleaned_text": cleaned,
                    "gloss_sequence": gloss.strip(),
                    "split": split
                })
                aug_idx += 1

    return augmented

def build_full_dataset(output_dir: str = "data/processed") -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Build the entire dataset splits and save CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    all_records = []

    for sample in RAW_DATA_SAMPLES:
        aug_list = augment_sample(sample)
        all_records.extend(aug_list)

    full_df = pd.DataFrame(all_records)
    # Deduplicate
    full_df = full_df.drop_duplicates(subset=["english_text"]).reset_index(drop=True)

    splits = {
        "train": full_df[full_df["split"] == "train"].reset_index(drop=True),
        "val": full_df[full_df["split"] == "val"].reset_index(drop=True),
        "test": full_df[full_df["split"] == "test"].reset_index(drop=True),
        "unseen_test": full_df[full_df["split"] == "unseen"].reset_index(drop=True),
    }

    full_df.to_csv(os.path.join(output_dir, "all_samples.csv"), index=False)
    for name, df in splits.items():
        df.to_csv(os.path.join(output_dir, f"{name}.csv"), index=False)
        print(f"[Dataset] Saved {name}.csv with {len(df)} samples across {df['category'].nunique()} categories.")

    return full_df, splits

if __name__ == "__main__":
    df, splits = build_full_dataset()
    print(f"Total Dataset Size: {len(df)} samples across categories:")
    print(df["category"].value_counts())
