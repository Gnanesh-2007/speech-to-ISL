"""
Speaker-aware and stratified dataset splitting utilities for Speech-to-ISL.
"""

import pandas as pd
from typing import Tuple

def split_speaker_aware(df: pd.DataFrame, test_speakers: list = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset ensuring test speakers do not appear in training set."""
    if test_speakers is None:
        test_speakers = ["SPK_E"]
        
    test_df = df[df["speaker_id"].isin(test_speakers)].copy().reset_index(drop=True)
    remaining_df = df[~df["speaker_id"].isin(test_speakers)].copy().reset_index(drop=True)
    
    val_size = int(len(remaining_df) * 0.15)
    val_df = remaining_df.iloc[:val_size].copy().reset_index(drop=True)
    train_df = remaining_df.iloc[val_size:].copy().reset_index(drop=True)
    
    return train_df, val_df, test_df
