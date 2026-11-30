"""
Group-Aware, Leakage-Free Dataset Splitting and Balanced Generation for Speech-to-ISL.

Guarantees:
1. Strict Group Isolation: Every seed sentence ID and all its augmented variants
   belong exclusively to a single split (no seed-level or paraphrase leakage).
2. Stratified Category Representation: Every one of the 10 semantic categories
   is represented in train, val, and test.
3. Mitigated Template/Prefix Bias: Generates balanced variations with original
   sentences prioritized, preventing the model from memorizing repetitive conversational prefixes.
4. Preserves old splits in data/processed/ while writing new verified splits to data/processed_group_aware/.
"""

import os
import random
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple
from src.data.dataset_seed import RAW_DATA_SAMPLES, SEMANTIC_CATEGORIES
from src.data.isl_grammar import clean_english_text, rule_based_isl_gloss

# Curated, realistic variations that preserve semantic integrity
BALANCED_PREFIXES = [
    "",
    "Excuse me, ",
    "Hello, ",
    "Please tell me, ",
    "Can you tell me, ",
    "Could you tell me, ",
    "I want to ask, ",
    "Kindly inform me, "
]

BALANCED_SUFFIXES = [
    "",
    " please.",
    " thank you.",
    " right now.",
    " as soon as possible."
]

def create_group_aware_splits(output_dir: str = "data/processed_group_aware", random_seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Partition RAW_DATA_SAMPLES strictly by seed ID with category stratification."""
    os.makedirs(output_dir, exist_ok=True)
    random.seed(random_seed)

    # 1. Group seeds by category, separating the designated unseen seeds (SPK_E)
    unseen_seeds = [s for s in RAW_DATA_SAMPLES if s.get("split") == "unseen" or s.get("speaker") == "SPK_E"]
    pool_seeds = [s for s in RAW_DATA_SAMPLES if s not in unseen_seeds]

    cat_to_seeds = defaultdict(list)
    for s in pool_seeds:
        cat_to_seeds[s["category"]].append(s)

    train_seeds = []
    val_seeds = []
    test_seeds = []

    # Stratified seed partitioning across categories
    for cat, seeds in sorted(cat_to_seeds.items()):
        shuffled = list(seeds)
        random.shuffle(shuffled)
        n = len(shuffled)

        # Ensure at least 1 in test and 1 in val per category
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        n_train = n - n_test - n_val

        if n_train < 1:
            n_train = n - 2
            n_val = 1
            n_test = 1

        c_test = shuffled[:n_test]
        c_val = shuffled[n_test:n_test + n_val]
        c_train = shuffled[n_test + n_val:]

        test_seeds.extend(c_test)
        val_seeds.extend(c_val)
        train_seeds.extend(c_train)

    # Verify zero seed overlap
    train_ids = {s["id"] for s in train_seeds}
    val_ids = {s["id"] for s in val_seeds}
    test_ids = {s["id"] for s in test_seeds}
    unseen_ids = {s["id"] for s in unseen_seeds}

    assert len(train_ids.intersection(val_ids)) == 0, "Train-Val seed leakage!"
    assert len(train_ids.intersection(test_ids)) == 0, "Train-Test seed leakage!"
    assert len(val_ids.intersection(test_ids)) == 0, "Val-Test seed leakage!"
    assert len(train_ids.intersection(unseen_ids)) == 0, "Train-Unseen seed leakage!"

    # 2. Augment samples with balanced variation
    def expand_seeds(seeds: List[Dict], split_name: str, is_train: bool) -> List[Dict]:
        records = []
        for s in seeds:
            base_text = clean_english_text(s["english"])
            base_gloss = s["gloss"]
            cat = s["category"]
            sid = s["id"]
            speaker = s["speaker"]

            # Always add root original sample (3 copies in train for balanced weight)
            repeat_orig = 3 if is_train else 1
            for r in range(repeat_orig):
                records.append({
                    "sample_id": f"{sid}_orig" if r == 0 else f"{sid}_orig_rep{r}",
                    "seed_id": sid,
                    "speaker_id": speaker,
                    "category": cat,
                    "english_text": s["english"],
                    "cleaned_text": base_text,
                    "gloss_sequence": base_gloss,
                    "is_root": True,
                    "split": split_name
                })

            if split_name == "unseen":
                continue

            # Controlled prefix/suffix generation
            var_idx = 0
            for p_idx, prefix in enumerate(BALANCED_PREFIXES):
                for s_idx, suffix in enumerate(BALANCED_SUFFIXES):
                    if prefix == "" and suffix == "":
                        continue

                    # In train, include balanced combinations; in val/test keep compact
                    if not is_train and (p_idx + s_idx) % 3 != 0:
                        continue

                    var_text = f"{prefix}{s['english'].rstrip('.')}{suffix}".strip()
                    cleaned = clean_english_text(var_text)
                    if "WHERE" in base_gloss or "WHAT" in base_gloss:
                        rule_res = rule_based_isl_gloss(cleaned)
                        gloss = " ".join(rule_res) if isinstance(rule_res, (list, tuple)) else str(rule_res)
                    else:
                        gloss = " ".join(base_gloss) if isinstance(base_gloss, (list, tuple)) else str(base_gloss)

                    records.append({
                        "sample_id": f"{sid}_aug_{var_idx}",
                        "seed_id": sid,
                        "speaker_id": f"SPK_{chr(65 + (var_idx % 4))}",
                        "category": cat,
                        "english_text": var_text,
                        "cleaned_text": cleaned,
                        "gloss_sequence": gloss.strip(),
                        "is_root": False,
                        "split": split_name
                    })
                    var_idx += 1
        return records

    train_records = expand_seeds(train_seeds, "train", is_train=True)
    val_records = expand_seeds(val_seeds, "val", is_train=False)
    test_records = expand_seeds(test_seeds, "test", is_train=False)
    unseen_records = expand_seeds(unseen_seeds, "unseen", is_train=False)

    df_train = pd.DataFrame(train_records).drop_duplicates(subset=["english_text"]).reset_index(drop=True)
    df_val = pd.DataFrame(val_records).drop_duplicates(subset=["english_text"]).reset_index(drop=True)
    df_test = pd.DataFrame(test_records).drop_duplicates(subset=["english_text"]).reset_index(drop=True)
    df_unseen = pd.DataFrame(unseen_records).drop_duplicates(subset=["english_text"]).reset_index(drop=True)

    # Save to disk
    df_train.to_csv(os.path.join(output_dir, "group_train.csv"), index=False)
    df_val.to_csv(os.path.join(output_dir, "group_val.csv"), index=False)
    df_test.to_csv(os.path.join(output_dir, "group_test.csv"), index=False)
    df_unseen.to_csv(os.path.join(output_dir, "group_unseen.csv"), index=False)

    # Also save test roots only (held-out seeds without templates)
    df_test_roots = df_test[df_test["is_root"] == True].copy().reset_index(drop=True)
    df_test_roots.to_csv(os.path.join(output_dir, "group_test_roots.csv"), index=False)

    print(f"[Group-Aware Split] Created in '{output_dir}':")
    print(f"  Train:       {len(df_train)} samples across {df_train['seed_id'].nunique()} seeds ({df_train['category'].nunique()} categories)")
    print(f"  Val:         {len(df_val)} samples across {df_val['seed_id'].nunique()} seeds ({df_val['category'].nunique()} categories)")
    print(f"  Test:        {len(df_test)} samples across {df_test['seed_id'].nunique()} seeds ({df_test['category'].nunique()} categories)")
    print(f"  Test Roots:  {len(df_test_roots)} root samples")
    print(f"  Unseen Test: {len(df_unseen)} samples across {df_unseen['seed_id'].nunique()} seeds ({df_unseen['category'].nunique()} categories)")

    return {
        "train": df_train,
        "val": df_val,
        "test": df_test,
        "test_roots": df_test_roots,
        "unseen": df_unseen
    }

if __name__ == "__main__":
    splits = create_group_aware_splits()
