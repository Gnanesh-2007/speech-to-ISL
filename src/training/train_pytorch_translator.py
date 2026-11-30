"""
Training and Evaluation Pipeline for PyTorch Sequence-to-Sequence ISL Translator.
Trains with attention, teacher forcing, validation monitoring, and comprehensive
comparative benchmarking against the rule-based grammar baseline.
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.dataset import Vocabulary, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN
from src.data.isl_grammar import rule_based_isl_gloss, clean_english_text
from src.models.pytorch_seq2seq import PyTorchSeq2Seq, PAD_ID, UNK_ID, SOS_ID, EOS_ID

class ParallelTextDataset(Dataset):
    """PyTorch Dataset for Parallel English to ISL Gloss Sequences."""
    def __init__(self, df: pd.DataFrame, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.samples = []
        for _, row in df.iterrows():
            src_text = str(row["cleaned_text"]).lower().strip()
            tgt_text = str(row["gloss_sequence"]).strip()
            src_tokens = src_text.split()
            tgt_tokens = tgt_text.split()

            src_ids = [src_vocab.token2id.get(t, UNK_ID) for t in src_tokens]
            tgt_ids = [SOS_ID] + [tgt_vocab.token2id.get(t, UNK_ID) for t in tgt_tokens] + [EOS_ID]

            if src_ids and tgt_ids:
                self.samples.append((src_ids, tgt_ids, src_tokens, tgt_tokens, src_text, tgt_text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_fn(batch):
    """Dynamic padding batch collator."""
    src_ids_list, tgt_ids_list, src_toks, tgt_toks, src_texts, tgt_texts = zip(*batch)
    src_lens = [len(s) for s in src_ids_list]
    tgt_lens = [len(t) for t in tgt_ids_list]

    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    padded_src = [s + [PAD_ID] * (max_src - len(s)) for s in src_ids_list]
    padded_tgt = [t + [PAD_ID] * (max_tgt - len(t)) for t in tgt_ids_list]

    return (
        torch.tensor(padded_src, dtype=torch.long),
        torch.tensor(src_lens, dtype=torch.long),
        torch.tensor(padded_tgt, dtype=torch.long),
        src_texts,
        tgt_texts
    )

def compute_sequence_metrics(predictions: List[List[str]], targets: List[List[str]]) -> Dict:
    """Compute Exact Match, Token Precision, Token Recall, and Token F1."""
    exact_matches = 0
    total = len(predictions)
    precisions = []
    recalls = []
    f1s = []

    for pred, tgt in zip(predictions, targets):
        if pred == tgt:
            exact_matches += 1

        pred_set = set(pred)
        tgt_set = set(tgt)

        if not pred_set and not tgt_set:
            precisions.append(1.0)
            recalls.append(1.0)
            f1s.append(1.0)
            continue
        if not pred_set or not tgt_set:
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            continue

        common = pred_set.intersection(tgt_set)
        p = len(common) / len(pred_set)
        r = len(common) / len(tgt_set)
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "exact_match_pct": (exact_matches / total) * 100.0 if total > 0 else 0.0,
        "token_precision": float(np.mean(precisions)) if precisions else 0.0,
        "token_recall": float(np.mean(recalls)) if recalls else 0.0,
        "token_f1": float(np.mean(f1s)) if f1s else 0.0,
        "total_samples": total
    }

def train_and_evaluate(epochs: int = 15, batch_size: int = 64, lr: float = 0.003):
    print("=" * 70)
    print("Training PyTorch Sequence-to-Sequence English-to-ISL Translation Engine")
    print("=" * 70)

    train_path = os.path.join(_project_root, "data", "processed", "train.csv")
    val_path = os.path.join(_project_root, "data", "processed", "val.csv")
    test_path = os.path.join(_project_root, "data", "processed", "test.csv")
    unseen_path = os.path.join(_project_root, "data", "processed", "unseen_test.csv")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    df_unseen = pd.read_csv(unseen_path)

    print(f"Loaded datasets: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}, Unseen={len(df_unseen)}")

    # 1. Build clean Vocabularies from training data
    src_vocab = Vocabulary(is_target=False)
    tgt_vocab = Vocabulary(is_target=True)

    src_tokens_list = [str(t).lower().split() for t in df_train["cleaned_text"]]
    tgt_tokens_list = [str(g).split() for g in df_train["gloss_sequence"]]

    src_vocab.build_vocab(src_tokens_list, min_freq=1)
    tgt_vocab.build_vocab(tgt_tokens_list, min_freq=1)

    print(f"Vocabulary Sizes: Source (English) = {len(src_vocab)}, Target (ISL Gloss) = {len(tgt_vocab)}")

    # 2. Datasets and Loaders
    train_dataset = ParallelTextDataset(df_train, src_vocab, tgt_vocab)
    val_dataset = ParallelTextDataset(df_val, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 3. Model, Criterion, Optimizer
    model = PyTorchSeq2Seq(src_vocab, tgt_vocab, embed_dim=64, hidden_dim=96, dropout=0.1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    device = model.device
    print(f"Device: {device}")

    best_val_loss = float("inf")
    checkpoint_dir = os.path.join(_project_root, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "pytorch_seq2seq.pt")

    # 4. Training Loop
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for src, src_lens, tgt, _, _ in train_loader:
            src = src.to(device)
            src_lens = src_lens.to(device)
            tgt = tgt.to(device)

            optimizer.zero_grad()
            # Forward with teacher forcing
            output = model(src, src_lens, tgt, teacher_forcing_ratio=0.6)
            # output: [batch_size, tgt_len, vocab_size]
            # tgt: [batch_size, tgt_len]
            vocab_size = output.shape[-1]
            output_dim = output[:, 1:].reshape(-1, vocab_size)
            tgt_dim = tgt[:, 1:].reshape(-1)

            loss = criterion(output_dim, tgt_dim)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation step
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for src, src_lens, tgt, _, _ in val_loader:
                src = src.to(device)
                src_lens = src_lens.to(device)
                tgt = tgt.to(device)

                output = model(src, src_lens, tgt, teacher_forcing_ratio=0.5)
                vocab_size = output.shape[-1]
                output_dim = output[:, 1:].reshape(-1, vocab_size)
                tgt_dim = tgt[:, 1:].reshape(-1)
                loss = criterion(output_dim, tgt_dim)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save checkpoint each improving epoch
        if avg_val_loss < best_val_loss or epoch == epochs:
            best_val_loss = min(best_val_loss, avg_val_loss)
            model.save(best_model_path)
            print(f"  --> Saved checkpoint to {best_model_path}")

    t_total = time.time() - t_start
    print(f"Training completed in {t_total:.1f}s.")

    # 5. Comparative Evaluation on Held-Out Test Sets
    print("\n" + "=" * 70)
    print("COMPARATIVE EVALUATION: Neural Seq2Seq vs. Rule-Based Baseline")
    print("=" * 70)

    best_model = PyTorchSeq2Seq.load(best_model_path, device=device)

    def evaluate_split(df_split: pd.DataFrame, split_name: str) -> Dict:
        neural_preds = []
        rule_preds = []
        target_seqs = []

        for _, row in df_split.iterrows():
            text = str(row["english_text"])
            tgt = str(row["gloss_sequence"]).split()
            target_seqs.append(tgt)

            # Neural translation
            n_res = best_model.translate_tokens(text)
            neural_preds.append(n_res["gloss_sequence"])

            # Rule-based translation
            r_res = rule_based_isl_gloss(text)
            rule_preds.append(r_res)

        neural_metrics = compute_sequence_metrics(neural_preds, target_seqs)
        rule_metrics = compute_sequence_metrics(rule_preds, target_seqs)

        return {
            "split": split_name,
            "neural": neural_metrics,
            "rule": rule_metrics,
            "samples_count": len(df_split)
        }

    test_eval = evaluate_split(df_test, "Held-Out Test (test.csv)")
    unseen_eval = evaluate_split(df_unseen, "Out-of-Domain Unseen Test (unseen_test.csv)")

    print(f"\n--- {test_eval['split']} ({test_eval['samples_count']} samples) ---")
    print(f"Neural Model:   Exact Match = {test_eval['neural']['exact_match_pct']:.2f}% | Token F1 = {test_eval['neural']['token_f1']:.4f} | Prec = {test_eval['neural']['token_precision']:.4f} | Recall = {test_eval['neural']['token_recall']:.4f}")
    print(f"Rule Baseline:  Exact Match = {test_eval['rule']['exact_match_pct']:.2f}% | Token F1 = {test_eval['rule']['token_f1']:.4f} | Prec = {test_eval['rule']['token_precision']:.4f} | Recall = {test_eval['rule']['token_recall']:.4f}")

    print(f"\n--- {unseen_eval['split']} ({unseen_eval['samples_count']} samples) ---")
    print(f"Neural Model:   Exact Match = {unseen_eval['neural']['exact_match_pct']:.2f}% | Token F1 = {unseen_eval['neural']['token_f1']:.4f} | Prec = {unseen_eval['neural']['token_precision']:.4f} | Recall = {unseen_eval['neural']['token_recall']:.4f}")
    print(f"Rule Baseline:  Exact Match = {unseen_eval['rule']['exact_match_pct']:.2f}% | Token F1 = {unseen_eval['rule']['token_f1']:.4f} | Prec = {unseen_eval['rule']['token_precision']:.4f} | Recall = {unseen_eval['rule']['token_recall']:.4f}")

    # Save benchmark CSV
    results_dir = os.path.join(_project_root, "results", "metrics")
    os.makedirs(results_dir, exist_ok=True)
    bench_rows = [
        {
            "Dataset Split": test_eval["split"],
            "System": "PyTorch Neural Seq2Seq",
            "Exact Match (%)": f"{test_eval['neural']['exact_match_pct']:.2f}%",
            "Token F1": round(test_eval['neural']['token_f1'], 4),
            "Token Precision": round(test_eval['neural']['token_precision'], 4),
            "Token Recall": round(test_eval['neural']['token_recall'], 4),
            "Samples": test_eval["samples_count"]
        },
        {
            "Dataset Split": test_eval["split"],
            "System": "Rule-Based ISL Grammar",
            "Exact Match (%)": f"{test_eval['rule']['exact_match_pct']:.2f}%",
            "Token F1": round(test_eval['rule']['token_f1'], 4),
            "Token Precision": round(test_eval['rule']['token_precision'], 4),
            "Token Recall": round(test_eval['rule']['token_recall'], 4),
            "Samples": test_eval["samples_count"]
        },
        {
            "Dataset Split": unseen_eval["split"],
            "System": "PyTorch Neural Seq2Seq",
            "Exact Match (%)": f"{unseen_eval['neural']['exact_match_pct']:.2f}%",
            "Token F1": round(unseen_eval['neural']['token_f1'], 4),
            "Token Precision": round(unseen_eval['neural']['token_precision'], 4),
            "Token Recall": round(unseen_eval['neural']['token_recall'], 4),
            "Samples": unseen_eval["samples_count"]
        },
        {
            "Dataset Split": unseen_eval["split"],
            "System": "Rule-Based ISL Grammar",
            "Exact Match (%)": f"{unseen_eval['rule']['exact_match_pct']:.2f}%",
            "Token F1": round(unseen_eval['rule']['token_f1'], 4),
            "Token Precision": round(unseen_eval['rule']['token_precision'], 4),
            "Token Recall": round(unseen_eval['rule']['token_recall'], 4),
            "Samples": unseen_eval["samples_count"]
        }
    ]
    pd.DataFrame(bench_rows).to_csv(os.path.join(results_dir, "neural_vs_rule_benchmark.csv"), index=False)
    print(f"\nSaved benchmark table to {os.path.join(results_dir, 'neural_vs_rule_benchmark.csv')}")

    return best_model

if __name__ == "__main__":
    train_and_evaluate(epochs=5, batch_size=64, lr=0.002)

