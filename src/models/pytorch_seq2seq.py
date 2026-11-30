"""
Production PyTorch Sequence-to-Sequence Neural Translation Model with Bahdanau Attention.
Maps spoken English sentence token sequences directly into ordered Indian Sign Language (ISL) gloss tokens.
"""

import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Tuple, Optional
from src.data.dataset import Vocabulary, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN

PAD_ID = 0
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3

class EncoderRNN(nn.Module):
    """Bidirectional GRU Encoder."""
    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src)) # [batch_size, src_len, embed_dim]
        outputs, hidden = self.gru(embedded)
        # outputs: [batch_size, src_len, hidden_dim * 2]
        # hidden: [2, batch_size, hidden_dim]
        combined_hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1) # [batch_size, hidden_dim * 2]
        dec_init_hidden = torch.tanh(self.fc_hidden(combined_hidden)) # [batch_size, hidden_dim]
        return outputs, dec_init_hidden

class BahdanauAttention(nn.Module):
    """Additive Attention Mechanism."""
    def __init__(self, enc_hidden_dim: int, dec_hidden_dim: int):
        super().__init__()
        self.W_a = nn.Linear(enc_hidden_dim * 2, dec_hidden_dim, bias=False)
        self.U_a = nn.Linear(dec_hidden_dim, dec_hidden_dim, bias=False)
        self.v_a = nn.Linear(dec_hidden_dim, 1, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # dec_hidden: [batch_size, dec_hidden_dim]
        # enc_outputs: [batch_size, src_len, enc_hidden_dim * 2]
        src_len = enc_outputs.shape[1]
        dec_hidden_expanded = dec_hidden.unsqueeze(1).repeat(1, src_len, 1) # [batch_size, src_len, dec_hidden_dim]
        energy = torch.tanh(self.W_a(enc_outputs) + self.U_a(dec_hidden_expanded)) # [batch_size, src_len, dec_hidden_dim]
        scores = self.v_a(energy).squeeze(2) # [batch_size, src_len]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e10)

        attn_weights = torch.softmax(scores, dim=1) # [batch_size, src_len]
        return attn_weights

class DecoderRNN(nn.Module):
    """Attention-based GRU Decoder."""
    def __init__(self, output_dim: int, embed_dim: int, enc_hidden_dim: int, dec_hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.output_dim = output_dim
        self.attention = BahdanauAttention(enc_hidden_dim, dec_hidden_dim)
        self.embedding = nn.Embedding(output_dim, embed_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(embed_dim + enc_hidden_dim * 2, dec_hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(embed_dim + dec_hidden_dim + enc_hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_tok: torch.Tensor, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # input_tok: [batch_size]
        input_tok = input_tok.unsqueeze(1) # [batch_size, 1]
        embedded = self.dropout(self.embedding(input_tok)) # [batch_size, 1, embed_dim]

        attn_weights = self.attention(dec_hidden, enc_outputs, mask=mask) # [batch_size, src_len]
        attn_weights_unsqueezed = attn_weights.unsqueeze(1) # [batch_size, 1, src_len]
        context = torch.bmm(attn_weights_unsqueezed, enc_outputs) # [batch_size, 1, enc_hidden_dim * 2]

        gru_input = torch.cat((embedded, context), dim=2) # [batch_size, 1, embed_dim + enc_hidden_dim * 2]
        output, dec_hidden = self.gru(gru_input, dec_hidden.unsqueeze(0)) # dec_hidden: [1, batch_size, dec_hidden_dim]
        dec_hidden = dec_hidden.squeeze(0)

        output = output.squeeze(1) # [batch_size, dec_hidden_dim]
        context = context.squeeze(1) # [batch_size, enc_hidden_dim * 2]
        embedded = embedded.squeeze(1) # [batch_size, embed_dim]

        logits = self.fc_out(torch.cat((output, context, embedded), dim=1)) # [batch_size, output_dim]
        return logits, dec_hidden, attn_weights

class PyTorchSeq2Seq(nn.Module):
    """Full End-to-End Sequence-to-Sequence Model with Vocabulary mapping."""
    def __init__(self, src_vocab: Vocabulary, tgt_vocab: Vocabulary, embed_dim: int = 64, hidden_dim: int = 96, dropout: float = 0.15):
        super().__init__()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.encoder = EncoderRNN(len(src_vocab), embed_dim, hidden_dim, dropout)
        self.decoder = DecoderRNN(len(tgt_vocab), embed_dim, hidden_dim, hidden_dim, dropout)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, src: torch.Tensor, src_lengths: torch.Tensor, tgt: torch.Tensor, teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size = src.shape[0]
        max_tgt_len = tgt.shape[1]
        tgt_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(batch_size, max_tgt_len, tgt_vocab_size, device=self.device)
        enc_outputs, dec_hidden = self.encoder(src, src_lengths)
        mask = (src != PAD_ID).to(self.device)

        input_tok = tgt[:, 0] # Initial <SOS> tokens

        for t in range(1, max_tgt_len):
            logits, dec_hidden, _ = self.decoder(input_tok, dec_hidden, enc_outputs, mask=mask)
            outputs[:, t, :] = logits
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(1)
            input_tok = tgt[:, t] if teacher_force else top1

        return outputs

    def translate_tokens(self, src_text: str, max_len: int = 16, repetition_penalty: float = 1.35) -> Dict:
        """
        Autoregressive decoding with repetition penalty and consecutive token deduplication.
        Prevents degenerative output looping (e.g. TEACHER TEACHER -> TEACHER).
        """
        self.eval()
        tokens = src_text.lower().strip().split()
        if not tokens:
            return {"gloss_sequence": [], "confidence": 0.0, "is_empty": True}

        src_ids = [self.src_vocab.token2id.get(t, UNK_ID) for t in tokens]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_lengths = torch.tensor([len(src_ids)], dtype=torch.long, device=self.device)

        with torch.no_grad():
            enc_outputs, dec_hidden = self.encoder(src_tensor, src_lengths)
            mask = (src_tensor != PAD_ID).to(self.device)

            input_tok = torch.tensor([SOS_ID], dtype=torch.long, device=self.device)
            decoded_ids = []
            log_probs = []

            for _ in range(max_len):
                logits, dec_hidden, _ = self.decoder(input_tok, dec_hidden, enc_outputs, mask=mask)
                
                # Apply repetition penalty to already decoded token IDs
                if repetition_penalty > 1.0 and decoded_ids:
                    for prev_id in set(decoded_ids):
                        if prev_id < logits.shape[1]:
                            if logits[0, prev_id] > 0:
                                logits[0, prev_id] /= repetition_penalty
                            else:
                                logits[0, prev_id] *= repetition_penalty

                probs = torch.softmax(logits, dim=1)
                best_prob, top1 = probs.max(1)
                best_token_id = int(top1.item())

                if best_token_id == EOS_ID:
                    break

                decoded_ids.append(best_token_id)
                log_probs.append(float(best_prob.item()))
                input_tok = top1

        raw_glosses = [self.tgt_vocab.id2token.get(i, UNK_TOKEN) for i in decoded_ids]
        
        # Deduplicate immediate consecutive repeated tokens (e.g., [HOSPITAL, HOSPITAL] -> [HOSPITAL])
        clean_glosses = []
        for g in raw_glosses:
            if g in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN):
                continue
            if not clean_glosses or clean_glosses[-1] != g:
                clean_glosses.append(g)

        avg_confidence = float(np.mean(log_probs)) if log_probs else 0.0

        return {
            "gloss_sequence": clean_glosses,
            "confidence": avg_confidence,
            "raw_glosses": raw_glosses,
            "token_ids": decoded_ids,
            "is_empty": (len(clean_glosses) == 0)
        }

    def save(self, filepath: str):
        """Save weights and vocabularies to checkpoint file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "src_token2id": self.src_vocab.token2id,
            "tgt_token2id": self.tgt_vocab.token2id,
            "config": {
                "embed_dim": self.encoder.embedding.embedding_dim,
                "hidden_dim": self.encoder.gru.hidden_size
            }
        }, filepath)

    @classmethod
    def load(cls, filepath: str, device: Optional[str] = None) -> "PyTorchSeq2Seq":
        """Load trained model checkpoint supporting all saved formats."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(filepath, map_location=device, weights_only=False)

        if "src_vocab" in ckpt:
            src_vocab = ckpt["src_vocab"]
        else:
            src_vocab = Vocabulary(is_target=False)
            src_vocab.token2id = ckpt["src_token2id"]
            src_vocab.id2token = {v: k for k, v in src_vocab.token2id.items()}

        if "tgt_vocab" in ckpt:
            tgt_vocab = ckpt["tgt_vocab"]
        else:
            tgt_vocab = Vocabulary(is_target=True)
            tgt_vocab.token2id = ckpt["tgt_token2id"]
            tgt_vocab.id2token = {v: k for k, v in tgt_vocab.token2id.items()}

        cfg = ckpt.get("config", {})
        embed_dim = cfg.get("embed_dim", 96)
        hidden_dim = cfg.get("hidden_dim", 96)

        model = cls(
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim
        )
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict"))
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model

