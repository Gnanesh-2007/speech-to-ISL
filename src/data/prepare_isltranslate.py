"""
Pipeline script to build English-to-ISL parallel corpora from ISLTranslate.csv.
Applies:
1. Spoken English text cleaning and contraction normalization
2. Authentic ISL Grammar conversion (SOV syntax, WH-question end position, stopword pruning)
3. Reproducible train/validation/test splitting (80% / 10% / 10%)
4. Source and target vocabulary construction with frequency thresholds
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.isl_grammar import rule_based_isl_gloss, clean_english_text

def build_isltranslate_dataset(csv_path: str, output_dir: str = "data/isltranslate", seed: int = 42):
    print(f"Reading ISLTranslate raw CSV from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total raw rows: {len(df):,}")
    
    df = df.dropna(subset=["text"]).copy()
    print(f"Valid text rows: {len(df):,}")
    
    # Text cleaning
    df["cleaned_text"] = df["text"].apply(clean_english_text)
    
    # Filter empty texts
    df = df[df["cleaned_text"].str.strip() != ""].copy()
    
    # ISL Grammar conversion
    print("Converting English sentences to ISL Gloss sequences using Linguistic Grammar Engine...")
    gloss_lists = [rule_based_isl_gloss(t) for t in df["cleaned_text"]]
    df["gloss_sequence"] = [" ".join(g) for g in gloss_lists]
    df["src_len"] = df["cleaned_text"].apply(lambda t: len(t.split()))
    df["tgt_len"] = [len(g) for g in gloss_lists]
    
    # Keep non-empty targets
    df = df[(df["src_len"] > 0) & (df["tgt_len"] > 0)].copy()
    print(f"Valid parallel sentence pairs: {len(df):,}")
    
    # Train / Val / Test Split (80 / 10 / 10)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    
    n_total = len(df)
    n_train = int(0.80 * n_total)
    n_val = int(0.10 * n_total)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    all_path = os.path.join(output_dir, "all_pairs.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    df.to_csv(all_path, index=False)
    
    print(f"Saved dataset splits:")
    print(f"  Train: {len(train_df):,} -> {train_path}")
    print(f"  Val:   {len(val_df):,} -> {val_path}")
    print(f"  Test:  {len(test_df):,} -> {test_path}")
    print(f"  All:   {len(df):,} -> {all_path}")
    
    return train_path, val_path, test_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=r"C:\Users\maram\Downloads\DL Sign language project\ISLTranslate.csv")
    parser.add_argument("--out", type=str, default="data/isltranslate")
    args = parser.parse_args()
    build_isltranslate_dataset(args.csv, args.out)
