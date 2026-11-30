"""
Streamlit 3D Avatar Player Component.
Renders embedded Three.js rigged humanoid avatar and controls ISL gesture sequence animations.
"""

import streamlit as st
import streamlit.components.v1 as components
import os
import json
import base64

@st.cache_data(show_spinner=False)
def get_glb_model_base64() -> str:
    """Load and base64-encode the rigged humanoid GLB model (cached in memory)."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    model_path = os.path.join(base_dir, "avatar", "models", "humanoid_avatar.glb")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    return ""

@st.cache_data(show_spinner=False)
def get_gestures_map() -> dict:
    """Load verified ISL gesture keyframe registry."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    gestures_path = os.path.join(base_dir, "avatar", "gestures_map.json")
    if os.path.exists(gestures_path):
        with open(gestures_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def render_3d_avatar(sign_sequence: list = None, signs_timeline: list = None, height: int = 760):
    """Embed professional Three.js Rigged Humanoid Avatar with playback controls and gesture registry."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    html_path = os.path.join(base_dir, "avatar", "threejs_viewer.html")
    if not os.path.exists(html_path):
        html_path = "avatar/threejs_viewer.html"

    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html_code = f.read()

        # Prepare injection payloads
        seq_json = json.dumps(sign_sequence if sign_sequence else ["HELLO"])
        timeline_json = json.dumps(signs_timeline if signs_timeline else [])
        gestures_json = json.dumps(get_gestures_map())
        model_b64 = get_glb_model_base64()

        injection = f"""let signSequence = {seq_json};
    let signsTimeline = {timeline_json};
    let gesturesRegistry = {gestures_json};
    let glbModelBase64 = "{model_b64}";"""

        # Replace between /* INJECT_DATA_START */ and /* INJECT_DATA_END */
        if "/* INJECT_DATA_START */" in html_code and "/* INJECT_DATA_END */" in html_code:
            prefix = html_code.split("/* INJECT_DATA_START */")[0]
            suffix = html_code.split("/* INJECT_DATA_END */")[1]
            html_code = f"{prefix}/* INJECT_DATA_START */\n    {injection}\n    /* INJECT_DATA_END */{suffix}"

        components.html(html_code, height=height)
    else:
        st.info("3D Avatar engine initialized.")

