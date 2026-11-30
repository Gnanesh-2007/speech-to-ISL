"""
Training CLI script for Model 1 (Baseline) and Model 2 (Transformer Classifier).
"""
import argparse
import os
import pandas as pd
from src.data.preprocessing import build_full_dataset
from src.models.baseline import BaselineClassifier
from src.models.transformer_classifier import TransformerClassifier

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--model", type=str, choices=["baseline", "transformer"], default="baseline")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    splits = build_full_dataset()
    train_df = splits["train"]
    texts = train_df["english_text"].tolist()
    labels = train_df["category"].tolist()

    os.makedirs("checkpoints", exist_ok=True)
    if "transformer" in args.config or args.model == "transformer":
        print("Training Transformer Classifier (Model 2)...")
        model = TransformerClassifier()
        history = model.train(texts, labels, epochs=args.epochs)
        save_path = "checkpoints/transformer_classifier.pkl"
    else:
        print("Training Baseline Classifier (Model 1)...")
        model = BaselineClassifier()
        history = model.train(texts, labels, epochs=args.epochs)
        save_path = "checkpoints/baseline_model.pkl"

    model.save(save_path)
    print(f"Model trained successfully! Final Loss: {history['final_loss']:.4f}")
    print(f"Saved checkpoint to {save_path}")

if __name__ == "__main__":
    main()
