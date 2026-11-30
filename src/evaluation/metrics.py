"""
Classification evaluation metrics: Accuracy, Precision, Recall, Macro/Weighted F1,
and Confusion Matrix calculations.
"""

import numpy as np
from typing import List, Dict
from src.data.dataset_seed import SEMANTIC_CATEGORIES

def compute_classification_metrics(y_true: List[str], y_pred: List[str], categories: List[str] = SEMANTIC_CATEGORIES) -> Dict:
    """Calculate multi-class accuracy, precision, recall, and F1 scores."""
    cat2id = {c: i for i, c in enumerate(categories)}
    num_classes = len(categories)
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for yt, yp in zip(y_true, y_pred):
        idx_t = cat2id.get(yt, 0)
        idx_p = cat2id.get(yp, 0)
        cm[idx_t, idx_p] += 1

    total_samples = len(y_true)
    accuracy = np.trace(cm) / max(total_samples, 1)

    precisions = []
    recalls = []
    f1s = []
    class_report = {}

    for i, cat in enumerate(categories):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = (2 * p * r) / max(p + r, 1e-12)

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

        class_report[cat] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1_score": round(float(f1), 4),
            "support": int(np.sum(cm[i, :]))
        }

    macro_f1 = float(np.mean(f1s))
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))

    return {
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "categories": categories,
        "class_report": class_report
    }
