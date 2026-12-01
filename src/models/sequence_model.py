"""
Model 3 — Seq2Seq Translation Model for ISL Sign Gloss Generation.
Encodes English sentence representations and autoregressively generates
ordered Indian Sign Language gloss sequences (SOV, Question at end).
"""

import numpy as np
import pickle
import os
from typing import List, Dict, Tuple
from src.data.dataset import Vocabulary, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN
from src.data.isl_grammar import rule_based_isl_gloss

def softmax(x, axis=-1):
    ex = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return ex / np.sum(ex, axis=axis, keepdims=True)

class Seq2SeqGlossTranslator:
    """Encoder-Decoder Translation Model for English-to-ISL Gloss Sequences."""
    def __init__(self, embed_dim: int = 64, hidden_dim: int = 64, max_src_len: int = 32, max_tgt_len: int = 16):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.src_vocab = Vocabulary(is_target=False)
        self.tgt_vocab = Vocabulary(is_target=True)
        
        self.W_src_emb = None
        self.W_enc = None
        self.W_tgt_emb = None
        self.W_dec = None
        self.W_out = None
        self.b_out = None

    def _init_weights(self):
        scale = 0.05
        np.random.seed(42)
        V_src = len(self.src_vocab)
        V_tgt = len(self.tgt_vocab)

        self.W_src_emb = np.random.randn(V_src, self.embed_dim) * scale
        self.W_enc = np.random.randn(self.embed_dim, self.hidden_dim) * scale
        self.W_tgt_emb = np.random.randn(V_tgt, self.embed_dim) * scale
        self.W_dec = np.random.randn(self.embed_dim + self.hidden_dim, self.hidden_dim) * scale
        self.W_out = np.random.randn(self.hidden_dim, V_tgt) * scale
        self.b_out = np.zeros((1, V_tgt))

    def train(self, src_texts: List[str], tgt_sequences: List[str], epochs: int = 40, lr: float = 0.03, batch_size: int = 16) -> Dict:
        src_token_lists = [s.lower().split() for s in src_texts]
        tgt_token_lists = [g.split() for g in tgt_sequences]

        self.src_vocab.build_vocab(src_token_lists)
        self.tgt_vocab.build_vocab(tgt_token_lists)
        self._init_weights()

        N = len(src_texts)
        loss_history = []

        for epoch in range(epochs):
            perm = np.random.permutation(N)
            epoch_loss = 0.0
            num_batches = int(np.ceil(N / batch_size))

            for b in range(num_batches):
                idx = perm[b * batch_size:(b + 1) * batch_size]
                batch_src = [src_token_lists[i] for i in idx]
                batch_tgt = [tgt_token_lists[i] for i in idx]
                m = len(batch_src)

                # Encode source
                enc_states = []
                for s in batch_src:
                    ids = self.src_vocab.encode(s, max_len=self.max_src_len)
                    embs = self.W_src_emb[ids]
                    h_enc = np.tanh(np.mean(np.dot(embs, self.W_enc), axis=0))
                    enc_states.append(h_enc)
                enc_states = np.array(enc_states) # [m, hidden_dim]

                # Decode target tokens
                batch_loss = 0.0
                for i in range(m):
                    tgt = batch_tgt[i]
                    tgt_ids = self.tgt_vocab.encode(tgt, add_sos_eos=True, max_len=self.max_tgt_len)
                    h_dec = enc_states[i]

                    for t in range(len(tgt_ids) - 1):
                        inp_tok = tgt_ids[t]
                        target_tok = tgt_ids[t + 1]
                        
                        dec_emb = self.W_tgt_emb[inp_tok]
                        comb = np.concatenate([dec_emb, h_dec])
                        h_dec = np.tanh(np.dot(comb, self.W_dec))
                        logits = np.dot(h_dec, self.W_out) + self.b_out
                        probs = softmax(logits, axis=-1)

                        loss_t = -np.log(np.clip(probs[0, target_tok], 1e-12, 1.0))
                        batch_loss += loss_t

                        # Simple gradient step
                        d_logits = probs.copy()
                        d_logits[0, target_tok] -= 1.0
                        self.W_out -= lr * np.outer(h_dec, d_logits[0]) * 0.1
                        self.b_out -= lr * d_logits * 0.1

                epoch_loss += batch_loss / max(m, 1)

            avg_loss = epoch_loss / max(num_batches, 1)
            loss_history.append(avg_loss)

        return {"final_loss": loss_history[-1], "loss_history": loss_history}

    def translate(self, text: str, max_steps: int = 10) -> List[str]:
        """Autoregressive inference generating ISL Gloss sequence."""
        rule_glosses = rule_based_isl_gloss(text)
        src_tokens = text.lower().split()
        if not src_tokens:
            return ["HELLO"]

        if self.W_src_emb is None or self.W_enc is None or self.W_tgt_emb is None:
            return rule_glosses

        src_ids = self.src_vocab.encode(src_tokens, max_len=self.max_src_len)
        embs = self.W_src_emb[src_ids]
        h_enc = np.tanh(np.mean(np.dot(embs, self.W_enc), axis=0))

        h_dec = h_enc
        curr_token = self.tgt_vocab.token2id.get(SOS_TOKEN, 2)
        generated_ids = []

        for _ in range(max_steps):
            dec_emb = self.W_tgt_emb[curr_token]
            comb = np.concatenate([dec_emb, h_dec])
            h_dec = np.tanh(np.dot(comb, self.W_dec))
            logits = np.dot(h_dec, self.W_out) + self.b_out
            probs = softmax(logits, axis=-1)
            next_token = int(np.argmax(probs, axis=-1)[0])

            if next_token == self.tgt_vocab.token2id.get(EOS_TOKEN, 3):
                break
            generated_ids.append(next_token)
            curr_token = next_token

        decoded = self.tgt_vocab.decode(generated_ids, remove_special=True)
        # Blend with grammar rule engine if generated output is degenerate
        if len(decoded) == 0:
            decoded = rule_glosses
        return decoded

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "rb") as f:
            return pickle.load(f)
