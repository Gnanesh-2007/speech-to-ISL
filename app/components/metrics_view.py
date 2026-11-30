"""
Visual Benchmarks, Metric Charts, and Confusion Matrix Viewer for Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import json

def render_research_benchmarks():
    st.subheader("📊 Deep Learning Model Benchmarks & Comparison")
    st.markdown("""
    Evaluation results across **Model 1 (Baseline Classifier)**, **Model 2 (Transformer Encoder)**, 
    **Model 3 (Seq2Seq Translator)**, and **Model 4 (Proposed Multi-Task System)**.
    """)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    
    # 0. ISLTranslate 31k Deep Learning Benchmark (BiLSTM vs. Transformer)
    st.markdown("### 🏆 Large-Scale Deep Learning Benchmark: BiLSTM vs. Transformer (ISLTranslate 31,215 Corpus)")
    isl_bench_json = os.path.join(base_dir, "results", "isltranslate_benchmarks", "benchmark_summary.json")
    if os.path.exists(isl_bench_json):
        with open(isl_bench_json, "r", encoding="utf-8") as f:
            bench_data = json.load(f)
        
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Total Corpus Size", f"{bench_data['train_size'] + bench_data['val_size'] + bench_data['test_size']:,} pairs")
        with col_m2:
            st.metric("English Vocabulary", f"{bench_data['source_vocab_size']:,} words")
        with col_m3:
            st.metric("ISL Target Glosses", f"{bench_data['target_vocab_size']:,} signs")

        rows = []
        for name, metrics in bench_data["models"].items():
            rows.append({
                "Model / Architecture": name.replace("_", " "),
                "Exact Match (%)": f"{metrics['exact_match_pct']}%",
                "Macro Token F1": f"{metrics['macro_token_f1']:.4f}",
                "Training Split": "24,972 sentences",
                "Evaluation Split": "Held-Out Test (3,122 sentences)"
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # 1. Phase 6 Multi-System Generalization Benchmark
    st.markdown("### 🔬 Phase 6: Multi-System Generalization Benchmark (Trustworthy Baselines)")
    phase6_csv = os.path.join(base_dir, "results", "phase6_metrics", "phase6_multisystem_comparison.csv")
    if os.path.exists(phase6_csv):
        df_p6 = pd.read_csv(phase6_csv)
        st.dataframe(df_p6, use_container_width=True)

    # 2. Phase 5 System Comparison & Validation Benchmark
    st.markdown("### 🛡️ Phase 5: Group-Aware Translation Quality & Leakage-Free Validation")
    phase5_csv = os.path.join(base_dir, "results", "phase5_metrics", "phase5_system_comparison.csv")
    if os.path.exists(phase5_csv):
        df_p5 = pd.read_csv(phase5_csv)
        st.dataframe(df_p5, use_container_width=True)
    
    # 2. Comparative Sequence Translation Table (Legacy)
    st.markdown("### 🔀 Comparative Translation: PyTorch Neural Seq2Seq vs. Rule-Based Baseline")
    seq_bench_csv = os.path.join(base_dir, "results", "metrics", "neural_vs_rule_benchmark.csv")
    if os.path.exists(seq_bench_csv):
        df_seq = pd.read_csv(seq_bench_csv)
        st.dataframe(df_seq, use_container_width=True)
    else:
        st.info("Run `python -m src.training.train_pytorch_translator` to generate sequence benchmark tables.")

    # 2. Multi-Model Intent Classification Comparison
    st.markdown("### 🧠 Semantic Intent Classification Benchmarks")
    bench_csv = os.path.join(base_dir, "results", "metrics", "benchmark_comparison.csv")
    if not os.path.exists(bench_csv):
        bench_csv = "results/metrics/benchmark_comparison.csv"
    if os.path.exists(bench_csv):
        df = pd.read_csv(bench_csv)
        st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🎯 Architectural Insights")
        st.markdown("""
        - **PyTorch Attention Seq2Seq**: Learns genuine autoregressive sign sequences with Bahdanau additive attention without degenerate loops.
        - **Rule-Based Baseline**: Maintains high precision on structured SVO-to-SOV grammar shifts and serves as an honest comparison benchmark.
        - **Generalization Challenges**: Synthetic template augmentation can cause over-specialization on training prefixes; real-world deployment requires authentic human-annotated parallel ISL corpora.
        """)

    with col2:
        st.markdown("#### 🔬 Evaluation Metric Definitions")
        st.markdown("""
        - **Token F1**: Harmonic mean of token-level precision and recall across glosses.
        - **Exact Match**: Percentage of sequences perfectly matching the ISL target.
        - **Token Precision / Recall**: Overlap between predicted gloss tokens and gold references.
        """)

