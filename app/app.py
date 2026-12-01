"""
Speech-to-ISL: Modern Interactive Streamlit Web Application (Phase 7 Premium Redesign).

Features:
- Balanced, responsive dual-column dashboard layout.
- Restrained dark navy/slate theme with crisp typography and single blue accent.
- Speech recognition (OpenAI Whisper) with live microphone and audio upload support.
- Deep Learning intent classification and neural sequence translation with rule fallback.
- Large, dedicated 3D Rigged Humanoid Avatar playback stage (Three.js WebGL).
- Dynamic sign sequence ribbon with clear visual hierarchy.
- Research benchmark comparison and Indian Sign Language (ISL) dictionary.
"""

import sys
import os

# Add project root to path so src/ and app/ imports resolve correctly
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import streamlit as st
import pandas as pd
import json
import time
from src.inference.pipeline import SpeechToISLPipeline

try:
    from components.avatar_player import render_3d_avatar
    from components.metrics_view import render_research_benchmarks
except ImportError:
    from app.components.avatar_player import render_3d_avatar
    from app.components.metrics_view import render_research_benchmarks

st.set_page_config(
    page_title="Speech-to-ISL | Indian Sign Language Translation",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional Restrained Dark Navy/Slate CSS Theme
st.markdown("""
<style>
    /* Global Reset & Spacing */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 96%;
    }
    
    /* Typography */
    .app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.8rem;
        margin-bottom: 1.2rem;
    }
    .app-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .app-title span {
        color: #38bdf8;
    }
    .app-subtitle {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
    .app-badge {
        background: #1e293b;
        border: 1px solid #334155;
        color: #38bdf8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 12px;
    }
    
    /* Section Containers */
    .panel-box {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .panel-header {
        font-size: 1rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Sign Sequence Badges */
    .gloss-ribbon {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        padding: 10px 14px;
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        margin-top: 8px;
    }
    .gloss-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #1e293b;
        color: #f8fafc;
        border: 1px solid #334155;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 5px 12px;
        border-radius: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3);
    }
    .gloss-arrow {
        color: #64748b;
        font-weight: 800;
        font-size: 0.8rem;
    }
    .gloss-step {
        color: #38bdf8;
        font-size: 0.75rem;
    }

    /* Status Highlights */
    .status-badge-neural {
        background: rgba(37, 99, 235, 0.15);
        border: 1px solid #2563eb;
        color: #60a5fa;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .status-badge-rule {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid #d97706;
        color: #fbbf24;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_pipeline(_version: int = 2):
    import importlib
    import src.models.sequence_model as _seq_mod
    import src.models.multitask_model as _mt_mod
    import src.inference.pipeline as _pipe_mod
    importlib.reload(_seq_mod)
    importlib.reload(_mt_mod)
    importlib.reload(_pipe_mod)
    return _pipe_mod.SpeechToISLPipeline()

pipeline = get_pipeline(_version=2)

# Top Header
st.markdown("""
<div class="app-header">
    <div>
        <h1 class="app-title">🤟 Speech-to-ISL <span>Translation Studio</span></h1>
        <div class="app-subtitle">Accessible Spoken English to Indian Sign Language (ISL) Sequence Translation & 3D Avatar Playback</div>
    </div>
    <div>
        <span class="app-badge">Rigged Humanoid 3D • Whisper STT • PyTorch Seq2Seq</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation
tab1, tab2, tab3 = st.tabs([
    "🎙️ Live Translation & 3D Playback",
    "📊 Research Benchmarks & Model Evaluation",
    "📖 Indian Sign Language (ISL) Dictionary"
])

with tab1:
    # Responsive Dashboard: Left = Controls & Analysis (30%), Right = Massive 3D Avatar Stage (70%)
    col_input, col_avatar = st.columns([1.0, 2.3], gap="large")

    with col_input:
        st.markdown('<div class="panel-header">📝 1. Spoken English Input</div>', unsafe_allow_html=True)

        input_mode = st.radio(
            "Input Mode:",
            ["Text Input", "Microphone", "Audio Upload", "Sample Clips"],
            horizontal=True,
            label_visibility="collapsed"
        )

        input_payload = None
        is_audio = False
        should_process = False

        if input_mode == "Text Input":
            preset_sentences = [
                "Where is the library?",
                "Can you tell me where the hospital is located?",
                "I need help finding my classroom.",
                "This is an urgent emergency, call a doctor now!",
                "What is the time right now?",
                "Hello, nice to meet you.",
                "Thank you very much for your help."
            ]
            selected_preset = st.selectbox("Sample phrases:", ["-- Custom Input --"] + preset_sentences, label_visibility="collapsed")
            default_text = selected_preset if selected_preset != "-- Custom Input --" else "Where is the library?"
            text_val = st.text_area("Spoken English Sentence:", value=default_text, height=80)
            input_payload = text_val
            is_audio = False

            if st.button("🚀 Translate to Indian Sign Language", type="primary", use_container_width=True) or text_val.strip():
                should_process = True

        elif input_mode == "Microphone":
            st.markdown("Record spoken English sentence directly:")
            recorded_audio = st.audio_input("Record audio:", label_visibility="collapsed")
            if recorded_audio is not None:
                st.audio(recorded_audio)
                input_payload = recorded_audio
                is_audio = True
                if st.button("🎙️ Transcribe & Translate Recording", type="primary", use_container_width=True):
                    should_process = True
            else:
                st.caption("💡 Click the microphone icon above, speak your sentence, and press stop.")

        elif input_mode == "Audio Upload":
            st.markdown("Upload spoken audio file (`.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`):")
            uploaded_file = st.file_uploader("Upload audio:", type=["wav", "mp3", "ogg", "m4a", "flac"], label_visibility="collapsed")
            if uploaded_file is not None:
                st.audio(uploaded_file)
                input_payload = uploaded_file
                is_audio = True
                if st.button("🚀 Transcribe & Translate Uploaded Audio", type="primary", use_container_width=True):
                    should_process = True
            else:
                st.caption("💡 Select any spoken English audio file to transcribe with OpenAI Whisper.")

        else: # Sample Clips
            sample_options = {
                "Sample 1: 'Where is the library?'": os.path.join(_project_root, "data", "samples", "where_is_the_library.mp3"),
                "Sample 2: 'I need urgent medical help.'": os.path.join(_project_root, "data", "samples", "urgent_medical_help.mp3"),
                "Sample 3: 'Hello, what is the time right now?'": os.path.join(_project_root, "data", "samples", "time_question.mp3")
            }
            clip_choice = st.selectbox("Choose demo recording:", list(sample_options.keys()), label_visibility="collapsed")
            clip_path = sample_options[clip_choice]
            if os.path.exists(clip_path):
                st.audio(clip_path)
                input_payload = clip_path
                is_audio = True
                if st.button("🚀 Transcribe & Translate Demo Clip", type="primary", use_container_width=True):
                    should_process = True

        st.divider()

        # Pipeline Analysis & Breakdown Section
        st.markdown('<div class="panel-header">🧠 2. Deep Learning Understanding & Status</div>', unsafe_allow_html=True)

        result_data = None
        if should_process and input_payload is not None:
            with st.spinner("Processing speech recognition (Whisper) & neural translation..."):
                result_data = pipeline.process(input_payload, is_audio=is_audio)

        if result_data and result_data.get("success", False):
            # Whisper STT result (if audio mode)
            if is_audio:
                st.info(f"🎙️ **Whisper Speech-to-Text**: *\"{result_data['raw_input']}\"* (Language: `{result_data.get('stt_language', 'en')}`)")

            # Semantic Intent and Confidence
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Semantic Intent", result_data["semantic_category"])
            with m2:
                st.metric("Intent Confidence", f"{result_data['model_confidence'] * 100:.1f}%")
            with m3:
                src_label = "Neural Seq2Seq" if result_data.get("translation_source") == "neural" else "Rule Baseline"
                st.metric("Translation Mode", src_label)

            # Translation Source Badge
            if result_data.get("translation_source") == "neural":
                st.markdown('<div class="status-badge-neural">🧠 Active Translation Engine: <strong>PyTorch Neural Seq2Seq (Bahdanau Attention)</strong></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-badge-rule">📏 Active Translation Engine: <strong>Rule-Based ISL Grammar (Safety Fallback)</strong></div>', unsafe_allow_html=True)

            # Disclaimers
            if result_data.get("unsupported_vocabulary"):
                st.caption(f"⚠️ *Fingerspelling fallback active for vocabulary not in primary ISL lexicon: `{'`, `'.join(result_data['unsupported_vocabulary'])}`*")
            if result_data.get("unvalidated_animations"):
                st.caption(f"ℹ️ *Motion keyframes for `{'`, `'.join(result_data['unvalidated_animations'])}` are procedural approximations pending linguistic verification.*")

            # Comparative Model Output Expander
            with st.expander("🔬 Compare Neural vs. Rule-Based Output", expanded=False):
                c_n, c_r = st.columns(2)
                with c_n:
                    st.caption("**🧠 PyTorch Neural Output:**")
                    n_gloss = result_data.get("neural_gloss_sequence", [])
                    st.code(" -> ".join(n_gloss) if n_gloss else "None generated", language="text")
                with c_r:
                    st.caption("**📏 Rule-Based Grammar Output:**")
                    r_gloss = result_data.get("rule_gloss_sequence", [])
                    st.code(" -> ".join(r_gloss) if r_gloss else "None generated", language="text")

            # Kinematics Detail Expander
            with st.expander("🔍 Sign Kinematics & Gesture Articulation", expanded=False):
                for item in result_data.get("signs_timeline", []):
                    st.markdown(f"**Step {item['step']}: {item['gloss']}** ({item['category']})")
                    st.caption(f"- Handshape: `{item['handshape']}` | Location: `{item['location']}` | Movement: `{item['movement']}`")
                    st.caption(f"- Description: {item['description']}")
                    st.divider()

        elif result_data and not result_data.get("success", False):
            st.error(f"❌ {result_data.get('error', 'Translation failed.')}")
        else:
            st.caption("👈 Select an input sentence or speak into the microphone, then click Translate to inspect translation status.")

    with col_avatar:
        hdr_col, size_col = st.columns([1.4, 1.0])
        with hdr_col:
            st.markdown('<div class="panel-header">🤖 3. 3D Rigged Humanoid Avatar Stage</div>', unsafe_allow_html=True)
        with size_col:
            stage_mode = st.radio("Display Size:", ["Standard (760px)", "Cinema Max (900px)"], horizontal=True, label_visibility="collapsed")
            stage_h = 900 if "900" in stage_mode else 760

        # Active Glosses and Timeline
        active_glosses = ["HELLO"]
        active_timeline = []
        if result_data and result_data.get("success", False):
            active_glosses = result_data.get("gloss_sequence", ["HELLO"])
            active_timeline = result_data.get("signs_timeline", [])
        elif not should_process:
            # Default preview
            active_glosses = ["WHERE", "LIBRARY"]
            active_timeline = [
                {"step": 1, "gloss": "WHERE", "category": "LOCATION", "description": "Open palms face upward, pivoting inquiringly."},
                {"step": 2, "gloss": "LIBRARY", "category": "LOCATION", "description": "Both flat hands open outwards like opening a book."}
            ]

        # Dedicated, spacious visual 3D Stage (height = 740px / 880px)
        render_3d_avatar(sign_sequence=active_glosses, signs_timeline=active_timeline, height=stage_h)

        # Predicted Sign Sequence Ribbon directly below avatar
        st.markdown("#### 🔤 Predicted ISL Sign Sequence (SOV Grammar)")
        gloss_badges = []
        for i, g in enumerate(active_glosses):
            gloss_badges.append(f'<span class="gloss-pill"><span class="gloss-step">#{i+1}</span> {g}</span>')
        ribbon_html = '<div class="gloss-ribbon">' + ' <span class="gloss-arrow">➔</span> '.join(gloss_badges) + '</div>'
        st.markdown(ribbon_html, unsafe_allow_html=True)

with tab2:
    render_research_benchmarks()

with tab3:
    st.subheader("📚 Indian Sign Language (ISL) Lexicon & Dictionary")
    st.markdown("Standard lexical dictionary covering common campus, emergency, daily life, and assistance vocabulary.")

    lex_path = os.path.join(_project_root, "data", "lexicon", "isl_dictionary.json")
    if not os.path.exists(lex_path):
        lex_path = "data/lexicon/isl_dictionary.json"
    if os.path.exists(lex_path):
        with open(lex_path, "r", encoding="utf-8") as f:
            lex_data = json.load(f)
        lex_rows = []
        for word, val in lex_data.items():
            lex_rows.append({
                "ISL Gloss": word,
                "Semantic Domain": val.get("category", ""),
                "Handshape": val.get("handshape", ""),
                "Location": val.get("location", ""),
                "Movement": val.get("movement", ""),
                "Two Handed": "Yes" if val.get("two_handed", False) else "No",
                "Kinematic Description": val.get("description", "")
            })
        df_lex = pd.DataFrame(lex_rows)
        search_query = st.text_input("🔍 Filter Dictionary by word or domain:", "")
        if search_query.strip():
            df_filtered = df_lex[df_lex["ISL Gloss"].str.contains(search_query.upper()) | df_lex["Semantic Domain"].str.contains(search_query.upper())]
            st.dataframe(df_filtered, use_container_width=True)
        else:
            st.dataframe(df_lex, use_container_width=True)
    else:
        st.info("Dictionary file data/lexicon/isl_dictionary.json ready.")
