# Real-Time Speech-to-Indian Sign Language (ISL) Translation System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-ff4b4b.svg)](https://streamlit.io/)
[![Three.js](https://img.shields.io/badge/Three.js-r128-black.svg)](https://threejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An assistive deep learning system that translates spoken English (including Indian English accents) into grammatically structured Indian Sign Language (ISL) gloss sequences and renders them via an interactive 3D WebGL humanoid avatar in real time.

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
4. **3D WebGL Rigged Avatar Engine**: Three.js humanoid avatar with anatomical hand gestures and fingerspelling.
5. **Interactive Training Pipeline**: [`notebooks/train_isl_model.ipynb`](notebooks/train_isl_model.ipynb) for GPU-accelerated training, validation, attention alignment heatmap visualization, and inference testing.

---

## 🏛️ System Architecture

```
[ Spoken Speech / Audio ]
           │
           ▼
[ Speech-to-Text Engine (Whisper / Vosk) ]
           │
           ▼  Transcribed Text (e.g., "Where is the library?")
[ NMT Gloss Translation Engine ]
   ├── Model A: BiLSTM + Bahdanau Additive Attention
   ├── Model B: Multi-Head Transformer Seq2Seq
   └── Model C: Linguistic Rule-Based Syntax Engine (Fallback)
           │
           ▼  Predicted ISL Glosses (e.g., ["LIBRARY", "WHAT"])
[ 3D WebGL Avatar Rendering Engine (Three.js) ]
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
├── app/                                        # Streamlit web application & components
│   ├── app.py                                  # Main dashboard entrypoint
│   └── components/                             # Avatar player & metrics viewers
├── avatar/                                     # Three.js 3D avatar web interface & animations
│   ├── models/                                 # Humanoid avatar 3D models (GLB)
│   ├── gestures_map.json                       # Verified ISL gesture keyframe registry
│   └── threejs_viewer.html                     # WebGL skeletal animation player
├── configs/                                    # Model hyperparameters & system configurations
├── data/                                       # Parallel ISL corpora, lexicons & splits
│   ├── isltranslate/                           # English-ISL parallel sentence pairs
│   └── lexicon/                                # Word-to-gloss dictionary
├── docs/                                       # Architectural specifications & documentation
├── notebooks/                                  # Jupyter notebooks for model training & evaluation
│   └── train_isl_model.ipynb                   # End-to-end BiLSTM & Transformer training
├── results/                                    # Training logs, loss curves & attention heatmaps
├── src/                                        # Modular Python packages
│   ├── speech/                                 # Whisper speech recognition pipeline
│   ├── models/                                 # BiLSTM & Transformer PyTorch architectures
│   ├── translation/                            # Linguistic rule engine & grammar transformations
│   └── evaluation/                             # BLEU, ROUGE, and sequence metrics
├── tests/                                      # Comprehensive test suite (36 passing tests)
├── requirements.txt                            # Python dependencies
└── README.md                                   # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Virtual Environment

```bash
# Clone the repository
git clone https://github.com/Gnanesh-2007/speech-to-ISL.git
cd speech-to-ISL

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Interactive Streamlit Web Application

```bash
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser to test live speech recognition, real-time ISL grammar translation, and 3D humanoid avatar gesture playback.

### 3. Model Training & Notebook Exploration

Open [`notebooks/train_isl_model.ipynb`](notebooks/train_isl_model.ipynb) locally or in Google Colab:
- Connect to a GPU runtime (e.g., T4/V100).
- Run all cells to execute training from scratch, display real-time loss & perplexity curves, plot Bahdanau attention alignment matrices, and test live sentences.

### 4. Running Unit & Pipeline Tests

```bash
pytest tests/ -v
```

---

## 📦 Model Checkpoints

Model weights (`.pt`, `.pkl`) are kept out of Git to maintain a lightweight repository. Pretrained checkpoints can be generated by running `notebooks/train_isl_model.ipynb` or downloaded from GitHub Releases. Place them in the `checkpoints/` directory.

---

## 👥 Contributors & Core Modules

- **Gnanesh**: Deep Learning Translation Engine, BiLSTM with Bahdanau Attention, Transformer Model, Loss Optimization.
- **Speech Pipeline**: Whisper & Vosk speech-to-text with Indian English accent adaptation.
- **ISL Linguistics**: Syntactic reordering rules (SVO to SOV, Wh-movement) & lexicon tokenization.
- **3D Avatar & Kinematics**: WebGL Three.js rigged humanoid animation and gesture interpolation.

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.
