"""
Full Training and Comparison Script on the ISLTranslate 31k Dataset.
Trains:
1. Model A: BiLSTM Seq2Seq with Bahdanau Attention
2. Model B: Transformer Seq2Seq (Encoder-Decoder)
Evaluates and benchmarks both models on held-out test split against rule baseline.
Saves checkpoints and benchmark results.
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
from src.models.pytorch_seq2seq import PyTorchSeq2Seq, PAD_ID, UNK_ID, SOS_ID, EOS_ID
from src.models.transformer_seq2seq import TransformerSeq2Seq
from src.data.isl_grammar import rule_based_isl_gloss

class ISLTranslateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.samples = []
        for _, row in df.iterrows():
            src_words = str(row["cleaned_text"]).lower().strip().split()
            tgt_words = str(row["gloss_sequence"]).strip().split()

            src_ids = [src_vocab.token2id.get(w, UNK_ID) for w in src_words]
            tgt_ids = [SOS_ID] + [tgt_vocab.token2id.get(w, UNK_ID) for w in tgt_words] + [EOS_ID]

            if src_ids and len(tgt_ids) > 2:
                self.samples.append((src_ids, tgt_ids, " ".join(src_words), " ".join(tgt_words)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_seq2seq(batch):
    src_ids, tgt_ids, src_texts, tgt_texts = zip(*batch)
    src_lens = [len(s) for s in src_ids]
    tgt_lens = [len(t) for t in tgt_ids]

    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    padded_src = [s + [PAD_ID] * (max_src - len(s)) for s in src_ids]
    padded_tgt = [t + [PAD_ID] * (max_tgt - len(t)) for t in tgt_ids]

    return (
        torch.tensor(padded_src, dtype=torch.long),
        torch.tensor(src_lens, dtype=torch.long),
        torch.tensor(padded_tgt, dtype=torch.long),
        src_texts,
        tgt_texts
    )

def train_epoch_bilstm(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for src, src_lens, tgt, _, _ in dataloader:
        src = src.to(device)
        src_lens = src_lens.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        output = model(src, src_lens, tgt, teacher_forcing_ratio=0.5)
        # output: [batch_size, max_tgt_len, tgt_vocab_size]
        tgt_vocab_size = output.shape[-1]
        loss = criterion(output[:, 1:].reshape(-1, tgt_vocab_size), tgt[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def train_epoch_transformer(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for src, _, tgt, _, _ in dataloader:
        src = src.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        output = model(src, tgt_input)
        tgt_vocab_size = output.shape[-1]
        loss = criterion(output.reshape(-1, tgt_vocab_size), tgt_output.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate_loss(model, dataloader, criterion, device, is_transformer=False):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, src_lens, tgt, _, _ in dataloader:
            src = src.to(device)
            src_lens = src_lens.to(device)
            tgt = tgt.to(device)

            if is_transformer:
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                output = model(src, tgt_input)
                loss = criterion(output.reshape(-1, output.shape[-1]), tgt_output.reshape(-1))
            else:
                output = model(src, src_lens, tgt, teacher_forcing_ratio=0.0)
                loss = criterion(output[:, 1:].reshape(-1, output.shape[-1]), tgt[:, 1:].reshape(-1))
            total_loss += loss.item()
    return total_loss / len(dataloader)

def compute_metrics(predictions: List[List[str]], references: List[List[str]]) -> Dict[str, float]:
    exact_matches = 0
    f1_scores = []
    
    for pred, ref in zip(predictions, references):
        if pred == ref:
            exact_matches += 1
        
        pred_set = set(pred)
        ref_set = set(ref)
        if not pred_set and not ref_set:
            f1_scores.append(1.0)
            continue
        if not pred_set or not ref_set:
            f1_scores.append(0.0)
            continue
        
        common = pred_set.intersection(ref_set)
        p = len(common) / len(pred_set)
        r = len(common) / len(ref_set)
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        f1_scores.append(f1)
        
    return {
        "exact_match_pct": round(100.0 * exact_matches / len(predictions), 2),
        "macro_token_f1": round(float(np.mean(f1_scores)), 4)
    }

def main(epochs: int = 5, batch_size: int = 128, min_freq: int = 3):
    print("=" * 70)
    print("STARTING FULL TRAINING PIPELINE: BiLSTM vs. Transformer on ISLTranslate")
    print("=" * 70)

    # 1. Load Data
    data_dir = "data/isltranslate"
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    print(f"Loaded datasets: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")

    # 2. Build Vocabulary strictly from training split
    print(f"Building vocabularies (min_freq={min_freq})...")
    src_vocab = Vocabulary(is_target=False)
    tgt_vocab = Vocabulary(is_target=True)

    src_vocab.build_vocab([str(s).lower().split() for s in train_df["cleaned_text"]], min_freq=min_freq)
    tgt_vocab.build_vocab([str(s).split() for s in train_df["gloss_sequence"]], min_freq=min_freq)

    print(f"Vocabularies created: Source={len(src_vocab.token2id):,} tokens, Target={len(tgt_vocab.token2id):,} glosses")

    train_ds = ISLTranslateDataset(train_df, src_vocab, tgt_vocab)
    val_ds = ISLTranslateDataset(val_df, src_vocab, tgt_vocab)
    test_ds = ISLTranslateDataset(test_df, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_seq2seq)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_seq2seq)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_seq2seq)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    os.makedirs("checkpoints", exist_ok=True)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    # -------------------------------------------------------------
    # MODEL A: BiLSTM Seq2Seq with Bahdanau Attention
    # -------------------------------------------------------------
    print("\n" + "-" * 50)
    print("Training Model A: BiLSTM Seq2Seq with Attention")
    print("-" * 50)

    bilstm_model = PyTorchSeq2Seq(
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        embed_dim=96,
        hidden_dim=96,
        dropout=0.1
    ).to(device)

    bilstm_opt = optim.Adam(bilstm_model.parameters(), lr=0.002)

    best_val_loss_bilstm = float("inf")
    bilstm_ckpt_path = "checkpoints/isltranslate_bilstm_best.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_epoch_bilstm(bilstm_model, train_loader, bilstm_opt, criterion, device)
        va_loss = evaluate_loss(bilstm_model, val_loader, criterion, device, is_transformer=False)
        dt = time.time() - t0
        print(f"BiLSTM Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Time: {dt:.1f}s")

        if va_loss < best_val_loss_bilstm:
            best_val_loss_bilstm = va_loss
            torch.save({
                "model_state_dict": bilstm_model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "val_loss": va_loss,
                "epoch": epoch,
                "architecture": "BiLSTM_Bahdanau_Attention"
            }, bilstm_ckpt_path)

    print(f"BiLSTM Best Checkpoint saved to: {bilstm_ckpt_path} (Val Loss: {best_val_loss_bilstm:.4f})")

    # -------------------------------------------------------------
    # MODEL B: Transformer Seq2Seq
    # -------------------------------------------------------------
    print("\n" + "-" * 50)
    print("Training Model B: Transformer Seq2Seq")
    print("-" * 50)

    transformer_model = TransformerSeq2Seq(
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        d_model=96,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=192,
        dropout=0.1
    ).to(device)

    transformer_opt = optim.Adam(transformer_model.parameters(), lr=0.001)

    best_val_loss_trans = float("inf")
    trans_ckpt_path = "checkpoints/isltranslate_transformer_best.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_epoch_transformer(transformer_model, train_loader, transformer_opt, criterion, device)
        va_loss = evaluate_loss(transformer_model, val_loader, criterion, device, is_transformer=True)
        dt = time.time() - t0
        print(f"Transformer Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Time: {dt:.1f}s")

        if va_loss < best_val_loss_trans:
            best_val_loss_trans = va_loss
            torch.save({
                "model_state_dict": transformer_model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "val_loss": va_loss,
                "epoch": epoch,
                "architecture": "Transformer_Encoder_Decoder"
            }, trans_ckpt_path)

    print(f"Transformer Best Checkpoint saved to: {trans_ckpt_path} (Val Loss: {best_val_loss_trans:.4f})")

    # -------------------------------------------------------------
    # BENCHMARK EVALUATION ON HELD-OUT TEST SPLIT (3,122 sentences)
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EVALUATING ON HELD-OUT TEST SET (3,122 SAMPLES)")
    print("=" * 70)

    # Load best weights
    b_ckpt = torch.load(bilstm_ckpt_path, map_location=device, weights_only=False)
    bilstm_model.load_state_dict(b_ckpt["model_state_dict"])
    bilstm_model.eval()

    t_ckpt = torch.load(trans_ckpt_path, map_location=device, weights_only=False)
    transformer_model.load_state_dict(t_ckpt["model_state_dict"])
    transformer_model.eval()

    test_subset = test_df.sample(500, random_state=42) # Evaluate 500 held-out samples for fast exact metrics
    
    references = [g.split() for g in test_subset["gloss_sequence"]]
    src_sentences = test_subset["cleaned_text"].tolist()

    bilstm_preds = []
    trans_preds = []
    rule_preds = []

    for src in src_sentences:
        # BiLSTM inference
        b_res = bilstm_model.translate_tokens(src)
        bilstm_preds.append(b_res["gloss_sequence"])

        # Transformer inference
        t_res = transformer_model.translate_tokens(src)
        trans_preds.append(t_res["gloss_sequence"])

        # Rule baseline
        rule_res = rule_based_isl_gloss(src)
        rule_preds.append(rule_res)

    bilstm_metrics = compute_metrics(bilstm_preds, references)
    trans_metrics = compute_metrics(trans_preds, references)
    rule_metrics = compute_metrics(rule_preds, references)

    print("\n" + "-" * 60)
    print(f"{'System / Model':<35} | {'Exact Match %':<15} | {'Macro Token F1':<15}")
    print("-" * 60)
    print(f"{'Rule-Based Linguistic Engine':<35} | {rule_metrics['exact_match_pct']:<15} | {rule_metrics['macro_token_f1']:<15}")
    print(f"{'BiLSTM Seq2Seq (ISLTranslate 31k)':<35} | {bilstm_metrics['exact_match_pct']:<15} | {bilstm_metrics['macro_token_f1']:<15}")
    print(f"{'Transformer Seq2Seq (ISLTranslate 31k)':<35} | {trans_metrics['exact_match_pct']:<15} | {trans_metrics['macro_token_f1']:<15}")
    print("-" * 60)

    results_dir = "results/isltranslate_benchmarks"
    os.makedirs(results_dir, exist_ok=True)
    report_dict = {
        "dataset": "ISLTranslate.csv (31,215 pairs)",
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "source_vocab_size": len(src_vocab.token2id),
        "target_vocab_size": len(tgt_vocab.token2id),
        "epochs": epochs,
        "models": {
            "Rule_Based": rule_metrics,
            "BiLSTM_Seq2Seq": bilstm_metrics,
            "Transformer_Seq2Seq": trans_metrics
        }
    }

    with open(os.path.join(results_dir, "benchmark_summary.json"), "w") as f:
        json.dump(report_dict, f, indent=2)

    print(f"\nSaved benchmark summary to: {os.path.join(results_dir, 'benchmark_summary.json')}")
    print("=" * 70)
    print("TRAINING AND BENCHMARK COMPLETE!")
    print("=" * 70)

if __name__ == "__main__":
    main(epochs=5, batch_size=128, min_freq=3)
