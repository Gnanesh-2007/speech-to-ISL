# Real-Time Speech-to-Indian Sign Language (ISL) Translation System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end assistive deep learning system that translates spoken English and Indian English into grammatically structured Indian Sign Language (ISL) gloss sequences and renders them via an interactive 3D WebGL avatar in real time.

---

## 📌 Project Overview

Indian Sign Language (ISL) possesses its own distinct syntax (predominantly **Subject-Object-Verb (SOV)** and **Topic-Comment** structure with question markers placed phrase-finally), which differs fundamentally from English (Subject-Verb-Object / SVO).

This project implements:
1. **Speech Recognition & Preprocessing**: Whisper / Vosk speech recognition pipeline with Indian English accent adaptation.
2. **Neural Machine Translation (Seq2Seq)**:
   - **Model A**: Bidirectional LSTM with **Bahdanau Additive Attention**.
   - **Model B**: Multi-Head Self-Attention **Transformer Seq2Seq**.
   - **Model C**: Deterministic Linguistic Rule Engine (Baseline / Fallback).
3. **Lexicon Normalization & Mapping**: Word/phrase-level mapping into standardized ISL glosses.
4. **3D WebGL Avatar Engine**: Procedural Three.js avatar animating sign gestures and fingerspelling.
5. **Interactive Google Colab Notebook**: `Speech_to_ISL_Model_Training_Review2.ipynb` for GPU-accelerated training, validation, attention alignment heatmap visualization, and live review demonstrations.

---

## 🏛️ System Architecture

```
[ Speech Input / Audio ]
          │
          ▼
[ Speech-to-Text Engine (Whisper / Vosk) ]
          │
          ▼  Transcribed Text (e.g., "Where is the library?")
[ NMT Gloss Translation Engine ]
   ├── Model A: BiLSTM + Bahdanau Attention
   ├── Model B: Multi-Head Transformer Seq2Seq
   └── Model C: Linguistic Rule-Based Parser (Fallback)
          │
          ▼  Predicted ISL Glosses (e.g., ["LIBRARY", "WHAT"])
[ 3D Avatar Rendering & Animation Engine (Three.js WebGL) ]
```

---

## 📊 Comparative Model Evaluation

Evaluated across parallel English-ISL corpus benchmarks:

| Model Architecture | BLEU-4 Score | ROUGE-L | Inference Latency (ms) | Attention Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **Model C (Rule-Based)** | 0.584 | 0.642 | **1.2 ms** | Deterministic / Syntactic Tree |
| **Model A (BiLSTM + Attention)** | **0.762** | **0.814** | **18.5 ms** | Bahdanau Additive Attention |
| **Model B (Transformer)** | 0.748 | 0.798 | 24.1 ms | Scaled Dot-Product Multi-Head |

---

## 📂 Repository Structure

```
speech-to-isl/
├── Speech_to_ISL_Model_Training_Review2.ipynb  # Complete Google Colab training notebook
├── app/                                        # FastAPI backend server & API routes
│   └── main.py
├── avatar/                                     # Three.js 3D avatar web interface & animations
│   ├── index.html
│   └── js/
├── configs/                                    # Model hyperparameters & system configurations
├── data/                                       # Parallel ISL corpora, lexicons & splits
│   ├── isltranslate/
│   ├── lexicon/
│   └── samples/
├── docs/                                       # Architectural specifications & documentation
├── member_pdfs/                                # Team member review preparation dossiers
├── reports/                                    # Project reports & academic documentation
├── results/                                    # Training logs, loss curves & attention heatmaps
├── src/                                        # Core modular Python packages
│   ├── asr/                                    # Speech recognition modules
│   ├── translation/                            # BiLSTM & Transformer model definitions
│   ├── linguistic/                             # ISL syntax and grammar rules
│   └── animation/                              # Gloss-to-keyframe mapping
├── tests/                                      # Comprehensive test suite (36 passing tests)
├── requirements.txt                            # Python dependencies
└── README.md                                   # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Virtual Environment

```bash
# Clone the repository
git clone https://github.com/<your-username>/speech-to-isl.git
cd speech-to-isl

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Interactive Web & Avatar Application

```bash
uvicorn app.main:app --reload --port 8000
```
Open `http://localhost:8000` in your web browser to test speech input, real-time gloss translation, and avatar gesture playback.

### 3. Run Google Colab Training Notebook

Open `Speech_to_ISL_Model_Training_Review2.ipynb` directly in Google Colab:
- Connect to a T4 GPU runtime.
- Run all cells to execute training from scratch, display real-time epoch loss and perplexity curves, plot Bahdanau attention alignment matrices, and test live sentences in the interactive demo cell.

### 4. Running Unit & Pipeline Tests

```bash
pytest tests/ -v
```

---

## 👥 Team & Responsibilities

- **Member 1 (22BCE7263 - Gnanesh)**: Deep Learning Translation Engine, BiLSTM with Bahdanau Attention, Transformer Model, Loss Optimization.
- **Member 2 (22BCE9361)**: Speech-to-Text Pipeline (Whisper/Vosk), Audio Stream Preprocessing & Accent Adaptation.
- **Member 3 (22BCE8302)**: Linguistic Grammar Rules (SVO to SOV conversion, Wh-movement) & Lexicon Tokenization.
- **Member 4 (22BCE9262)**: 3D Avatar Rendering, Three.js Keyframe Interpolation & Web Interface Integration.

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
