"""
Model 1: Baseline Text Classifier and Rule-Bridge Sequence Model.
Uses TF-IDF feature representations with a Multi-Layer Perceptron trained with Adam.
"""

import numpy as np
import pickle
import os
from typing import List, Dict, Tuple
from src.data.dataset_seed import SEMANTIC_CATEGORIES
from src.data.isl_grammar import rule_based_isl_gloss

class BaselineClassifier:
    """TF-IDF + Neural Softmax Classifier for Semantic Intent Classification."""
    def __init__(self, vocab_size: int = 500, num_classes: int = len(SEMANTIC_CATEGORIES)):
        self.num_classes = num_classes
        self.vocab = {}
        self.idf = {}
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.cat2id = {c: i for i, c in enumerate(SEMANTIC_CATEGORIES)}
        self.id2cat = {i: c for i, c in enumerate(SEMANTIC_CATEGORIES)}

    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in text.split() if w]

    def fit_tfidf(self, corpus: List[str]):
        doc_count = len(corpus)
        df_counts = {}
        for doc in corpus:
            tokens = set(self._tokenize(doc))
            for t in tokens:
                df_counts[t] = df_counts.get(t, 0) + 1

        sorted_words = sorted(df_counts.items(), key=lambda x: x[1], reverse=True)
        self.vocab = {w: idx for idx, (w, _) in enumerate(sorted_words)}
        self.idf = {w: np.log((doc_count + 1) / (count + 1)) + 1.0 for w, count in df_counts.items()}

    def transform_tfidf(self, texts: List[str]) -> np.ndarray:
        V = len(self.vocab)
        features = np.zeros((len(texts), max(V, 1)), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            if not tokens:
                continue
            tf = {}
            for t in tokens:
                if t in self.vocab:
                    tf[t] = tf.get(t, 0) + 1.0 / len(tokens)
            for t, val in tf.items():
                idx = self.vocab[t]
                features[i, idx] = val * self.idf.get(t, 1.0)
            norm = np.linalg.norm(features[i])
            if norm > 0:
                features[i] /= norm
        return features

    def init_weights(self, input_dim: int, hidden_dim: int = 64):
        np.random.seed(42)
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, self.num_classes) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, self.num_classes))

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = np.maximum(0, Z1) # ReLU
        Z2 = np.dot(A1, self.W2) + self.b2
        exp_Z = np.exp(Z2 - np.max(Z2, axis=1, keepdims=True))
        probs = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        return A1, probs

    def train(self, texts: List[str], labels: List[str], epochs: int = 60, lr: float = 0.01, batch_size: int = 16) -> Dict:
        self.fit_tfidf(texts)
        X = self.transform_tfidf(texts)
        Y_indices = np.array([self.cat2id.get(l, 0) for l in labels])
        N, D = X.shape
        self.init_weights(D, hidden_dim=64)

        # Adam optimizer
        mW1, vW1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        mb1, vb1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        mW2, vW2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        mb2, vb2 = np.zeros_like(self.b2), np.zeros_like(self.b2)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        loss_history = []
        for epoch in range(epochs):
            indices = np.random.permutation(N)
            epoch_loss = 0.0
            num_batches = int(np.ceil(N / batch_size))

            for b in range(num_batches):
                t += 1
                batch_idx = indices[b * batch_size:(b + 1) * batch_size]
                xb = X[batch_idx]
                yb = Y_indices[batch_idx]
                m = len(xb)

                # Forward
                a1, probs = self.forward(xb)
                batch_loss = -np.mean(np.log(np.clip(probs[np.arange(m), yb], 1e-12, 1.0)))
                epoch_loss += batch_loss

                # Backward
                dZ2 = probs.copy()
                dZ2[np.arange(m), yb] -= 1.0
                dZ2 /= m

                dW2 = np.dot(a1.T, dZ2)
                db2 = np.sum(dZ2, axis=0, keepdims=True)

                dA1 = np.dot(dZ2, self.W2.T)
                dZ1 = dA1 * (a1 > 0)

                dW1 = np.dot(xb.T, dZ1)
                db1 = np.sum(dZ1, axis=0, keepdims=True)

                # Adam updates
                for param, dparam, m_arr, v_arr in [(self.W1, dW1, mW1, vW1), (self.b1, db1, mb1, vb1), (self.W2, dW2, mW2, vW2), (self.b2, db2, mb2, vb2)]:
                    m_arr[:] = beta1 * m_arr + (1 - beta1) * dparam
                    v_arr[:] = beta2 * v_arr + (1 - beta2) * (dparam ** 2)
                    m_hat = m_arr / (1 - beta1 ** t)
                    v_hat = v_arr / (1 - beta2 ** t)
                    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

            avg_loss = epoch_loss / max(num_batches, 1)
            loss_history.append(avg_loss)

        return {"final_loss": loss_history[-1], "loss_history": loss_history}

    def predict(self, texts: List[str]) -> List[Dict]:
        X = self.transform_tfidf(texts)
        _, probs = self.forward(X)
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
