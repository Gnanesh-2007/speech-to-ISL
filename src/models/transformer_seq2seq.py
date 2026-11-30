"""
Transformer Sequence-to-Sequence model for English-to-ISL Gloss Translation.
Includes Positional Encoding, Multi-Head Attention, and autoregressive greedy decoding.
"""

import math
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from src.data.dataset import Vocabulary, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN

PAD_ID = 0
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class TransformerSeq2Seq(nn.Module):
    """
    Standard Encoder-Decoder Transformer for Sequence-to-Sequence translation.
    """
    def __init__(
        self,
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 128
    ):
        super().__init__()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.d_model = d_model
        
        self.src_embedding = nn.Embedding(len(src_vocab.token2id), d_model, padding_idx=PAD_ID)
        self.tgt_embedding = nn.Embedding(len(tgt_vocab.token2id), d_model, padding_idx=PAD_ID)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.generator = nn.Linear(d_model, len(tgt_vocab.token2id))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        mask = torch.triu(torch.full((sz, sz), float('-inf'), device=self.device), diagonal=1)
        return mask

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # src: [batch_size, src_len]
        # tgt: [batch_size, tgt_len]
        batch_size, tgt_len = tgt.shape
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt_len)

        src_key_padding_mask = (src == PAD_ID)
        tgt_key_padding_mask = (tgt == PAD_ID)

        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model))

        out = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        ) # [batch_size, tgt_len, d_model]

        logits = self.generator(out) # [batch_size, tgt_len, tgt_vocab_size]
        return logits

    def translate_tokens(self, src_text: str, max_len: int = 24, repetition_penalty: float = 1.35) -> Dict:
        """Autoregressive decoding of an input English sentence with repetition penalty."""
        self.eval()
        tokens = src_text.lower().strip().split()
        if not tokens:
            return {"gloss_sequence": [], "confidence": 0.0, "is_empty": True}

        src_ids = [self.src_vocab.token2id.get(t, UNK_ID) for t in tokens]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_key_padding_mask = (src_tensor == PAD_ID)

        with torch.no_grad():
            src_emb = self.pos_encoder(self.src_embedding(src_tensor) * math.sqrt(self.d_model))
            memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

            ys = torch.tensor([[SOS_ID]], dtype=torch.long, device=self.device)
            decoded_ids = []
            log_probs = []

            for _ in range(max_len):
                tgt_mask = self.generate_square_subsequent_mask(ys.size(1))
                tgt_emb = self.pos_encoder(self.tgt_embedding(ys) * math.sqrt(self.d_model))
                out = self.transformer.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
                logits = self.generator(out[:, -1]) # [1, tgt_vocab_size]

                # Repetition penalty
                if repetition_penalty > 1.0 and decoded_ids:
                    for prev_id in set(decoded_ids):
                        if prev_id < logits.shape[1]:
                            if logits[0, prev_id] > 0:
                                logits[0, prev_id] /= repetition_penalty
                            else:
                                logits[0, prev_id] *= repetition_penalty

                prob = torch.softmax(logits, dim=-1)
                next_word = logits.argmax(dim=-1).item()
                confidence = prob[0, next_word].item()
                log_probs.append(confidence)

                if next_word == EOS_ID:
                    break

                decoded_ids.append(next_word)
                ys = torch.cat([ys, torch.tensor([[next_word]], dtype=torch.long, device=self.device)], dim=1)

        raw_tokens = [self.tgt_vocab.id2token.get(i, UNK_TOKEN) for i in decoded_ids]
        clean_tokens = []
        for tok in raw_tokens:
            if tok in (PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN):
                continue
            if not clean_tokens or clean_tokens[-1] != tok:
                clean_tokens.append(tok)

        mean_conf = float(sum(log_probs) / len(log_probs)) if log_probs else 0.0
        return {
            "gloss_sequence": clean_tokens,
            "confidence": round(mean_conf, 4),
            "is_empty": len(clean_tokens) == 0
        }
