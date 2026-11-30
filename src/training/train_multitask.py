"""
Training CLI script for Model 4 (Combined Multi-Task System).
"""
import argparse
import os
import pandas as pd
from src.data.preprocessing import build_full_dataset
from src.models.multitask_model import MultiTaskISLSystem

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/multitask.yaml")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    splits = build_full_dataset()
    train_df = splits["train"]
    texts = train_df["english_text"].tolist()
    cats = train_df["category"].tolist()
    glosses = train_df["gloss_sequence"].tolist()

    os.makedirs("checkpoints", exist_ok=True)
    print("Training Proposed Multi-Task System (Model 4)...")
    model = MultiTaskISLSystem()
    results = model.train(texts, cats, glosses, epochs=args.epochs)
    
    save_path = "checkpoints/multitask_model.pkl"
    model.save(save_path)
    print("Multi-Task model trained successfully!")
    print(f"Combined Loss: {results['combined_loss']:.4f} | Cls Loss: {results['classification_loss']:.4f} | Seq Loss: {results['sequence_loss']:.4f}")
    print(f"Saved checkpoint to {save_path}")

if __name__ == "__main__":
    main()
