"""
Loss functions for classification and sequence generation.
"""
import numpy as np

def cross_entropy_loss(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-12) -> float:
    m = len(probs)
    return -float(np.mean(np.log(np.clip(probs[np.arange(m), targets], eps, 1.0))))

def multitask_loss(cls_loss: float, seq_loss: float, lambda_weight: float = 0.6) -> float:
    return float((1 - lambda_weight) * cls_loss + lambda_weight * seq_loss)
