"""
Training CLI script for Model 3 (Seq2Seq ISL Gloss Translator).
"""
import argparse
import os
import pandas as pd
from src.data.preprocessing import build_full_dataset
from src.models.sequence_model import Seq2SeqGlossTranslator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/seq2seq_gloss.yaml")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    splits = build_full_dataset()
    train_df = splits["train"]
    texts = train_df["english_text"].tolist()
    glosses = train_df["gloss_sequence"].tolist()

    os.makedirs("checkpoints", exist_ok=True)
    print("Training Seq2Seq ISL Gloss Translator (Model 3)...")
    model = Seq2SeqGlossTranslator()
    history = model.train(texts, glosses, epochs=args.epochs)
    
    save_path = "checkpoints/seq2seq_model.pkl"
    model.save(save_path)
    print(f"Seq2Seq model trained successfully! Final Loss: {history['final_loss']:.4f}")
    print(f"Saved checkpoint to {save_path}")

if __name__ == "__main__":
    main()
