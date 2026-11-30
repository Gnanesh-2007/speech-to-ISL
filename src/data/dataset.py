"""
Vocabulary, Tokenizer, and PyTorch / NumPy Dataset representations for Speech-to-ISL.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from src.data.dataset_seed import SEMANTIC_CATEGORIES

# Special Tokens
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

class Vocabulary:
    """Vocabulary mapping for words and ISL gloss tokens."""
    def __init__(self, is_target: bool = False):
        self.is_target = is_target
        self.token2id = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            SOS_TOKEN: 2,
            EOS_TOKEN: 3
        }
        self.id2token = {v: k for k, v in self.token2id.items()}

    def build_vocab(self, tokenized_texts: List[List[str]], min_freq: int = 1):
        freqs = {}
        for tokens in tokenized_texts:
            for t in tokens:
                t = t.strip()
                if t:
                    freqs[t] = freqs.get(t, 0) + 1

        for token, count in sorted(freqs.items()):
            if count >= min_freq and token not in self.token2id:
                new_id = len(self.token2id)
                self.token2id[token] = new_id
                self.id2token[new_id] = token

    def encode(self, tokens: List[str], add_sos_eos: bool = False, max_len: Optional[int] = None) -> List[int]:
        ids = []
        if add_sos_eos:
            ids.append(self.token2id[SOS_TOKEN])
        for t in tokens:
            ids.append(self.token2id.get(t, self.token2id[UNK_TOKEN]))
        if add_sos_eos:
            ids.append(self.token2id[EOS_TOKEN])
        if max_len is not None:
            if len(ids) > max_len:
                ids = ids[:max_len]
            else:
                ids = ids + [self.token2id[PAD_TOKEN]] * (max_len - len(ids))
        return ids

    def decode(self, ids: List[int], remove_special: bool = True) -> List[str]:
        tokens = []
        for i in ids:
            t = self.id2token.get(i, UNK_TOKEN)
            if remove_special and t in [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]:
                continue
            tokens.append(t)
        return tokens

    def __len__(self):
        return len(self.token2id)

class ISLDataset:
    """Structured dataset container for speech-to-ISL samples."""
    def __init__(self, df: pd.DataFrame, src_vocab: Vocabulary, tgt_vocab: Vocabulary, max_src_len: int = 32, max_tgt_len: int = 16):
        self.df = df.reset_index(drop=True)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.cat2id = {cat: idx for idx, cat in enumerate(SEMANTIC_CATEGORIES)}
        self.id2cat = {idx: cat for idx, cat in enumerate(SEMANTIC_CATEGORIES)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        src_tokens = str(row["cleaned_text"]).split()
        tgt_tokens = str(row["gloss_sequence"]).split()
        category = str(row["category"])

        src_ids = self.src_vocab.encode(src_tokens, add_sos_eos=False, max_len=self.max_src_len)
        tgt_ids = self.tgt_vocab.encode(tgt_tokens, add_sos_eos=True, max_len=self.max_tgt_len)
        cat_id = self.cat2id.get(category, 0)

        return {
            "sample_id": row["sample_id"],
            "english_text": row["english_text"],
            "src_tokens": src_tokens,
            "tgt_tokens": tgt_tokens,
            "src_ids": np.array(src_ids, dtype=np.int64),
            "tgt_ids": np.array(tgt_ids, dtype=np.int64),
            "cat_id": cat_id,
            "category": category
        }

def prepare_vocabs(train_df: pd.DataFrame) -> Tuple[Vocabulary, Vocabulary]:
    """Construct source (English) and target (ISL Gloss) vocabularies from training data."""
    src_texts = [str(x).split() for x in train_df["cleaned_text"]]
    tgt_texts = [str(x).split() for x in train_df["gloss_sequence"]]

    src_vocab = Vocabulary(is_target=False)
    src_vocab.build_vocab(src_texts, min_freq=1)

    tgt_vocab = Vocabulary(is_target=True)
    tgt_vocab.build_vocab(tgt_texts, min_freq=1)

    return src_vocab, tgt_vocab
