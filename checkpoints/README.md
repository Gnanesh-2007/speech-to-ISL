# Model Checkpoints

This directory is used to store trained neural network weights and serialized models for the Speech-to-ISL pipeline.

### Pretrained Weights
Large binary checkpoint files (`*.pt`, `*.pth`, `*.pkl`) are excluded from Git version control to keep the repository lightweight.

You can either:
1. **Train from scratch**: Run [`notebooks/train_isl_model.ipynb`](../notebooks/train_isl_model.ipynb) to train the BiLSTM Attention and Transformer Seq2Seq models.
2. **Download from Releases**: Pretrained checkpoints are hosted on GitHub Releases / Hugging Face Hub:
   - `isltranslate_bilstm_best.pt` (~12 MB): BiLSTM with Bahdanau Additive Attention
   - `isltranslate_transformer_best.pt` (~7.2 MB): 4-layer Multi-Head Transformer Seq2Seq
   - Place downloaded weights directly into this `checkpoints/` directory.
