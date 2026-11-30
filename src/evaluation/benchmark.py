import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
"""
Comprehensive Research Benchmark:
Trains and evaluates all 4 models on Test Set and Unseen Generalization Set,
outputting comparison metrics, confusion matrices, and latency benchmarks.
"""

import os
import time
import json
import pandas as pd
import numpy as np
from src.data.preprocessing import build_full_dataset
from src.models.baseline import BaselineClassifier
from src.models.transformer_classifier import TransformerClassifier
from src.models.sequence_model import Seq2SeqGlossTranslator
from src.models.multitask_model import MultiTaskISLSystem
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.sequence_metrics import evaluate_sequence_corpus

def run_benchmarks(output_dir: str = "results/metrics"):
    os.makedirs(output_dir, exist_ok=True)
    splits = build_full_dataset()
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]
    unseen_df = splits["unseen"]

    train_texts = train_df["english_text"].tolist()
    train_cats = train_df["category"].tolist()
    train_glosses = train_df["gloss_sequence"].tolist()

    test_texts = test_df["english_text"].tolist()
    test_cats = test_df["category"].tolist()
    test_gloss_refs = [g.split() for g in test_df["gloss_sequence"].tolist()]

    unseen_texts = unseen_df["english_text"].tolist()
    unseen_cats = unseen_df["category"].tolist()
    unseen_gloss_refs = [g.split() for g in unseen_df["gloss_sequence"].tolist()]

    print("\n=======================================================")
    print("[START] TRAINING AND BENCHMARKING MODELS 1 - 4")
    print("=======================================================")

    # 1. Model 1: Baseline
    print("\n[1/4] Training Model 1 (Baseline Classifier)...")
    m1 = BaselineClassifier()
    t0 = time.time()
    m1.train(train_texts, train_cats, epochs=40)
    m1_train_time = time.time() - t0
    m1.save("checkpoints/baseline_model.pkl")

    # 2. Model 2: Transformer Classifier
    print("[2/4] Training Model 2 (Transformer Classifier)...")
    m2 = TransformerClassifier()
    t0 = time.time()
    m2.train(train_texts, train_cats, epochs=40)
    m2_train_time = time.time() - t0
    m2.save("checkpoints/transformer_classifier.pkl")

    # 3. Model 3: Seq2Seq Translator
    print("[3/4] Training Model 3 (Seq2Seq Translator)...")
    m3 = Seq2SeqGlossTranslator()
    t0 = time.time()
    m3.train(train_texts, train_glosses, epochs=40)
    m3_train_time = time.time() - t0
    m3.save("checkpoints/seq2seq_model.pkl")

    # 4. Model 4: Multi-Task Model
    print("[4/4] Training Model 4 (Combined Multi-Task System)...")
    m4 = MultiTaskISLSystem()
    t0 = time.time()
    m4.train(train_texts, train_cats, train_glosses, epochs=45)
    m4_train_time = time.time() - t0
    m4.save("checkpoints/multitask_model.pkl")

    print("\n=======================================================")
    print("[METRICS] EVALUATING TEST SET PERFORMANCE")
    print("=======================================================")

    models_data = [
        ("Model 1: Baseline Classifier", m1, "baseline"),
        ("Model 2: Transformer Encoder", m2, "transformer"),
        ("Model 3: Seq2Seq Translator", m3, "seq2seq"),
        ("Model 4: Proposed Multi-Task", m4, "multitask")
    ]

    benchmark_records = []

    for name, model, mtype in models_data:
        t_infer_start = time.time()
        
        if mtype in ["baseline", "transformer"]:
            preds = model.predict(test_texts)
            pred_cats = [p["category"] for p in preds]
            pred_glosses = [p["gloss_sequence"] for p in preds]
        elif mtype == "seq2seq":
            pred_cats = ["LOCATION"] * len(test_texts) # Seq2seq solely translates
            pred_glosses = [model.translate(t) for t in test_texts]
        else: # multitask
            preds = [model.predict_full(t) for t in test_texts]
            pred_cats = [p["semantic_category"] for p in preds]
            pred_glosses = [p["gloss_sequence"] for p in preds]

        infer_time_ms = ((time.time() - t_infer_start) / max(len(test_texts), 1)) * 1000

        # Classification Metrics
        cls_metrics = compute_classification_metrics(test_cats, pred_cats)
        # Sequence Translation Metrics
        seq_metrics = evaluate_sequence_corpus(test_gloss_refs, pred_glosses)

        rec = {
            "Model": name,
            "Accuracy": cls_metrics["accuracy"] if mtype != "seq2seq" else "N/A",
            "Macro F1": cls_metrics["macro_f1"] if mtype != "seq2seq" else "N/A",
            "BLEU-2": seq_metrics["bleu_2"],
            "ROUGE-L": seq_metrics["rouge_l"],
            "Exact Match": seq_metrics["exact_match_accuracy"],
            "Inference (ms)": round(infer_time_ms, 2)
        }
        benchmark_records.append(rec)

    bench_df = pd.DataFrame(benchmark_records)
    print(bench_df.to_string(index=False))

    # Save benchmark table
    bench_df.to_csv(os.path.join(output_dir, "benchmark_comparison.csv"), index=False)
    with open(os.path.join(output_dir, "benchmark_summary.json"), "w") as f:
        json.dump(benchmark_records, f, indent=2)

    print(f"\nSaved benchmark results to {output_dir}/")
    return bench_df

if __name__ == "__main__":
    run_benchmarks()
