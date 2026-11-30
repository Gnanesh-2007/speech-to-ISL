"""
Model 2: Deep Transformer Encoder Classifier with Positional Encoding and Self-Attention.
"""

import numpy as np
import pickle
import os
from typing import List, Dict, Tuple
from src.data.dataset_seed import SEMANTIC_CATEGORIES
from src.data.isl_grammar import rule_based_isl_gloss

def softmax(x, axis=-1):
    ex = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return ex / np.sum(ex, axis=axis, keepdims=True)

class TransformerClassifier:
    """Self-Attention Transformer Encoder with Classification Head."""
    def __init__(self, vocab_size: int = 300, embed_dim: int = 64, num_classes: int = len(SEMANTIC_CATEGORIES), max_len: int = 32):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.max_len = max_len
        self.word2id = {"<PAD>": 0, "<UNK>": 1}
        self.id2word = {0: "<PAD>", 1: "<UNK>"}
        self.cat2id = {c: i for i, c in enumerate(SEMANTIC_CATEGORIES)}
        self.id2cat = {i: c for i, c in enumerate(SEMANTIC_CATEGORIES)}
        self._init_parameters()

    def _init_parameters(self):
        np.random.seed(42)
        scale = 0.1
        self.token_embeddings = np.random.randn(self.vocab_size, self.embed_dim) * scale
        self.pos_embeddings = np.zeros((self.max_len, self.embed_dim))
        for pos in range(self.max_len):
            for i in range(0, self.embed_dim, 2):
                self.pos_embeddings[pos, i] = np.sin(pos / (10000 ** ((2 * i) / self.embed_dim)))
                if i + 1 < self.embed_dim:
                    self.pos_embeddings[pos, i + 1] = np.cos(pos / (10000 ** ((2 * i) / self.embed_dim)))

        self.W_q = np.random.randn(self.embed_dim, self.embed_dim) * scale
        self.W_k = np.random.randn(self.embed_dim, self.embed_dim) * scale
        self.W_v = np.random.randn(self.embed_dim, self.embed_dim) * scale
        self.W_o = np.random.randn(self.embed_dim, self.embed_dim) * scale

        self.W_cls1 = np.random.randn(self.embed_dim, 64) * scale
        self.b_cls1 = np.zeros((1, 64))
        self.W_cls2 = np.random.randn(64, self.num_classes) * scale
        self.b_cls2 = np.zeros((1, self.num_classes))

    def build_vocab(self, texts: List[str]):
        for text in texts:
            for w in text.lower().split():
                if w not in self.word2id:
                    idx = len(self.word2id)
                    self.word2id[w] = idx
                    self.id2word[idx] = w
        self.vocab_size = max(len(self.word2id), self.vocab_size)
        self.token_embeddings = np.random.randn(self.vocab_size, self.embed_dim) * 0.1

    def encode_tokens(self, texts: List[str]) -> np.ndarray:
        batch_ids = np.zeros((len(texts), self.max_len), dtype=np.int64)
        for i, text in enumerate(texts):
            words = text.lower().split()[:self.max_len]
            for j, w in enumerate(words):
                batch_ids[i, j] = self.word2id.get(w, self.word2id["<UNK>"])
        return batch_ids

    def forward_encoder(self, token_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        B, T = token_ids.shape
        x = self.token_embeddings[token_ids] + self.pos_embeddings[:T]

        # Multi-Head Attention
        Q = np.dot(x, self.W_q)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.embed_dim)
        attn = softmax(scores, axis=-1)
        context = np.matmul(attn, V)
        attn_out = np.dot(context, self.W_o) + x # Residual

        mask = (token_ids != 0)[:, :, np.newaxis]
        pooled = np.sum(attn_out * mask, axis=1) / np.maximum(np.sum(mask, axis=1), 1)

        # Classification Head
        h1 = np.maximum(0, np.dot(pooled, self.W_cls1) + self.b_cls1)
        logits = np.dot(h1, self.W_cls2) + self.b_cls2
        probs = softmax(logits, axis=-1)
        return pooled, h1, probs

    def train(self, texts: List[str], labels: List[str], epochs: int = 50, lr: float = 0.01, batch_size: int = 16) -> Dict:
        self.build_vocab(texts)
        token_ids = self.encode_tokens(texts)
        y_indices = np.array([self.cat2id.get(l, 0) for l in labels])
        N = len(texts)

        mW2, vW2 = np.zeros_like(self.W_cls2), np.zeros_like(self.W_cls2)
        mb2, vb2 = np.zeros_like(self.b_cls2), np.zeros_like(self.b_cls2)
        mW1, vW1 = np.zeros_like(self.W_cls1), np.zeros_like(self.W_cls1)
        mb1, vb1 = np.zeros_like(self.b_cls1), np.zeros_like(self.b_cls1)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        loss_history = []
        for epoch in range(epochs):
            perm = np.random.permutation(N)
            epoch_loss = 0.0
            num_batches = int(np.ceil(N / batch_size))

            for b in range(num_batches):
                t += 1
                idx = perm[b * batch_size:(b + 1) * batch_size]
                xb = token_ids[idx]
                yb = y_indices[idx]
                m = len(xb)

                # Forward
                pooled, h1, probs = self.forward_encoder(xb)
                loss = -np.mean(np.log(np.clip(probs[np.arange(m), yb], 1e-12, 1.0)))
                epoch_loss += loss

                # Backward
                d_logits = probs.copy()
                d_logits[np.arange(m), yb] -= 1.0
                d_logits /= m

                dW_cls2 = np.dot(h1.T, d_logits)
                db_cls2 = np.sum(d_logits, axis=0, keepdims=True)

                dh1 = np.dot(d_logits, self.W_cls2.T) * (h1 > 0)
                dW_cls1 = np.dot(pooled.T, dh1)
                db_cls1 = np.sum(dh1, axis=0, keepdims=True)

                # Adam updates
                for param, dparam, m_arr, v_arr in [(self.W_cls2, dW_cls2, mW2, vW2), (self.b_cls2, db_cls2, mb2, vb2), (self.W_cls1, dW_cls1, mW1, vW1), (self.b_cls1, db_cls1, mb1, vb1)]:
                    m_arr[:] = beta1 * m_arr + (1 - beta1) * dparam
                    v_arr[:] = beta2 * v_arr + (1 - beta2) * (dparam ** 2)
                    m_hat = m_arr / (1 - beta1 ** t)
                    v_hat = v_arr / (1 - beta2 ** t)
                    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

                d_pooled = np.dot(dh1, self.W_cls1.T)
                for bi in range(m):
                    for ti in range(xb.shape[1]):
                        tok = xb[bi, ti]
                        if tok != 0:
                            self.token_embeddings[tok] -= lr * d_pooled[bi] * 0.2

            avg_loss = epoch_loss / max(num_batches, 1)
            loss_history.append(avg_loss)

        return {"final_loss": loss_history[-1], "loss_history": loss_history}

    def predict(self, texts: List[str]) -> List[Dict]:
        token_ids = self.encode_tokens(texts)
        _, _, probs = self.forward_encoder(token_ids)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)

        results = []
        for i, text in enumerate(texts):
            cat = self.id2cat[preds[i]]
            conf = float(confs[i])
            gloss_seq = rule_based_isl_gloss(text)
            results.append({
                "english": text,
                "category": cat,
                "confidence": conf,
                "all_probs": {self.id2cat[k]: float(probs[i, k]) for k in range(self.num_classes)},
                "gloss_sequence": gloss_seq
            })
        return results

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, "rb") as f:
            return pickle.load(f)
