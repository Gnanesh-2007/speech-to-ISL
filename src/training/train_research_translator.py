"""
Phase 6 Research Translator Training Pipeline.
Trains a refined PyTorch Sequence-to-Sequence translation model with:
1. Multi-word compound contraction (e.g. 'railway station' -> 'railway_station')
2. Strictly train-derived vocabularies from data/processed_group_aware/group_train.csv
3. Early stopping based strictly on group_val.csv validation loss
4. Saves checkpoint to checkpoints/pytorch_seq2seq_research.pt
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

from src.data.dataset import Vocabulary
from src.models.pytorch_seq2seq import PyTorchSeq2Seq, PAD_ID, UNK_ID, SOS_ID, EOS_ID
from src.data.isl_grammar import clean_english_text

COMPOUND_MAP = [
    ("railway station", "railway_station"),
    ("bus stand", "bus_stand"),
    ("police station", "police_station"),
    ("computer lab", "computer_lab"),
    ("computer laboratory", "computer_lab"),
    ("administrative office", "admin_office"),
    ("metro station", "metro_station"),
    ("take care", "take_care"),
    ("thank you", "thank_you"),
    ("good morning", "good_morning"),
    ("good night", "good_night"),
    ("good evening", "good_evening"),
    ("good afternoon", "good_afternoon"),
    ("drinking water", "water"),
    ("water bottle", "water_bottle"),
    ("application form", "application_form")
]

def preprocess_for_research(text: str) -> str:
    cleaned = clean_english_text(text).lower()
    for phrase, rep in COMPOUND_MAP:
        cleaned = cleaned.replace(phrase, rep)
    return cleaned

class ResearchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, src_vocab: Vocabulary, tgt_vocab: Vocabulary):
        self.samples = []
        for _, row in df.iterrows():
            src_text = preprocess_for_research(str(row["english_text"]))
            tgt_text = str(row["gloss_sequence"]).strip()
            src_tokens = src_text.split()
            tgt_tokens = tgt_text.split()

            src_ids = [src_vocab.token2id.get(t, UNK_ID) for t in src_tokens]
            tgt_ids = [SOS_ID] + [tgt_vocab.token2id.get(t, UNK_ID) for t in tgt_tokens] + [EOS_ID]

            if src_ids and tgt_ids:
                self.samples.append((src_ids, tgt_ids, src_text, tgt_text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def research_collate(batch):
    src_ids_list, tgt_ids_list, src_texts, tgt_texts = zip(*batch)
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

def train_research_model(epochs: int = 15, batch_size: int = 64, lr: float = 0.003, random_seed: int = 42):
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    print("=" * 70)
    print("TRAINING RESEARCH-GRADE TRANSLATION MODEL (PHASE 6)")
    print("=" * 70)

    train_path = os.path.join(_project_root, "data", "processed_group_aware", "group_train.csv")
    val_path = os.path.join(_project_root, "data", "processed_group_aware", "group_val.csv")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # 1. Build Vocabularies strictly from training data
    src_vocab = Vocabulary(is_target=False)
    tgt_vocab = Vocabulary(is_target=True)

    src_tokens_list = [preprocess_for_research(str(t)).split() for t in df_train["english_text"]]
    tgt_tokens_list = [str(g).split() for g in df_train["gloss_sequence"]]

    src_vocab.build_vocab(src_tokens_list, min_freq=1)
    tgt_vocab.build_vocab(tgt_tokens_list, min_freq=1)

    print(f"Strict Training Vocabularies: Source={len(src_vocab)}, Target={len(tgt_vocab)}")

    # 2. DataLoaders
    train_dataset = ResearchDataset(df_train, src_vocab, tgt_vocab)
    val_dataset = ResearchDataset(df_val, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=research_collate)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=research_collate)

    # 3. Model setup
    model = PyTorchSeq2Seq(src_vocab, tgt_vocab, embed_dim=64, hidden_dim=96, dropout=0.15)
    device = model.device

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    ckpt_path = os.path.join(_project_root, "checkpoints", "pytorch_seq2seq_research.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        tf_ratio = max(0.35, 0.6 - (epoch - 1) * 0.02)

        for src, src_lens, tgt, _, _ in train_loader:
            src = src.to(device)
            src_lens = src_lens.to(device)
            tgt = tgt.to(device)

            optimizer.zero_grad()
            output = model(src, src_lens, tgt, teacher_forcing_ratio=tf_ratio)

            vocab_size = output.shape[-1]
            output_flat = output[:, 1:].reshape(-1, vocab_size)
            tgt_flat = tgt[:, 1:].reshape(-1)

            loss = criterion(output_flat, tgt_flat)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for src, src_lens, tgt, _, _ in val_loader:
                src = src.to(device)
                src_lens = src_lens.to(device)
                tgt = tgt.to(device)

                output = model(src, src_lens, tgt, teacher_forcing_ratio=0.5)
                vocab_size = output.shape[-1]
                output_flat = output[:, 1:].reshape(-1, vocab_size)
                tgt_flat = tgt[:, 1:].reshape(-1)

                loss = criterion(output_flat, tgt_flat)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        # Save checkpoint strictly based on validation loss improvement
        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            model.save(ckpt_path)
            mark = " [BEST VAL LOSS CHECKPOINT SAVED]"
        else:
            mark = ""

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.5f}{mark}")

    print(f"\nTraining completed. Best Validation Loss: {best_val_loss:.4f} saved to {ckpt_path}")
    return ckpt_path

if __name__ == "__main__":
    train_research_model(epochs=12, batch_size=64, lr=0.003)
