"""
Phase 7 Test Suite: Premium UI Layout, High-Quality 3D Avatar, and Kinematics Validation.
"""

import os
import sys
import json
import struct
import pytest
import unittest

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from app.components.avatar_player import get_glb_model_base64, get_gestures_map
from src.inference.pipeline import SpeechToISLPipeline

class TestPhase7UIAvatar(unittest.TestCase):

    def setUp(self):
        self.glb_path = os.path.join(_project_root, "avatar", "models", "humanoid_avatar.glb")
        self.license_path = os.path.join(_project_root, "avatar", "models", "LICENSE.txt")
        self.html_path = os.path.join(_project_root, "avatar", "threejs_viewer.html")
        self.gestures_path = os.path.join(_project_root, "avatar", "gestures_map.json")
        self.app_path = os.path.join(_project_root, "app", "app.py")

    def test_01_avatar_license_documentation(self):
        """Verify 3D model asset license is properly documented in the project."""
        self.assertTrue(os.path.exists(self.license_path), "LICENSE.txt missing in avatar/models/")
        with open(self.license_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("humanoid_avatar.glb", content)
        self.assertIn("Royalty-Free", content)
        self.assertIn("70 bones", content)

    def test_02_threejs_viewer_html_structure_and_controls(self):
        """Verify viewer HTML contains all required playback controls, responsive handlers, and kinematics."""
        self.assertTrue(os.path.exists(self.html_path))
        with open(self.html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Check required control elements
        required_ids = [
            "canvas-container", "camera-reset-btn", "sequence-bar",
            "info-card", "info-sign-name", "info-val-badge", "info-sign-desc",
            "scrubber-container", "progress-track", "progress-fill", "time-display",
            "restart-btn", "prev-btn", "play-btn", "next-btn", "speed-select",
            "loading-overlay"
        ]
        for elem_id in required_ids:
            self.assertIn(f'id="{elem_id}"', html, f"Missing element with id='{elem_id}' in viewer HTML")

        # Check responsive resizing
        self.assertIn("ResizeObserver", html)
        self.assertIn("onWindowResize", html)

        # Check biomechanical finger curl with handedness sign inversion
        self.assertIn("signMultiplier", html)
        self.assertIn("targetZ", html)
        self.assertIn("applyFingerPose", html)

        # Check speed options
        for spd in ["0.5", "0.75", "1.0", "1.25", "1.5"]:
            self.assertIn(f'value="{spd}"', html, f"Missing speed option {spd}x in viewer HTML")

    def test_03_avatar_player_component_defaults(self):
        """Verify avatar player base64 loading and default height."""
        b64 = get_glb_model_base64()
        self.assertGreater(len(b64), 100_000, "Base64 encoded GLB must be non-empty and substantial")
        
        gestures = get_gestures_map()
        self.assertIsInstance(gestures, dict)
        self.assertGreaterEqual(len(gestures), 15)

    def test_04_gestures_registry_linguistic_validation_integrity(self):
        """Verify that validation flags in gestures_map reflect authentic evidence."""
        self.assertTrue(os.path.exists(self.gestures_path))
        with open(self.gestures_path, "r", encoding="utf-8") as f:
            registry = json.load(f)

        # Default fallback MUST NOT be claimed as validated
        self.assertFalse(registry["DEFAULT"]["is_validated"], "DEFAULT rest pose cannot be marked as validated ISL")

        # Procedural approximations must not be claimed as validated
        for unvalidated in ["CLASSROOM", "CALL", "UNDERSTAND", "NIGHT", "MORNING", "NEAREST"]:
            if unvalidated in registry:
                self.assertFalse(registry[unvalidated]["is_validated"], f"Sign '{unvalidated}' should be marked as pending validation")

        # Core linguistically validated signs
        for validated in ["HELLO", "THANK_YOU", "PLEASE", "HELP", "WHERE", "TIME", "ME", "YOU"]:
            self.assertIn(validated, registry)
            self.assertTrue(registry[validated]["is_validated"])

        # Check keyframe structure
        for sign_id, item in registry.items():
            for kf in item["keyframes"]:
                self.assertGreaterEqual(kf["t"], 0.0)
                self.assertLessEqual(kf["t"], 1.0)
                for bone, angles in kf["bones"].items():
                    self.assertEqual(len(angles), 3, f"Bone {bone} in {sign_id} must have 3 Euler angles")

    def test_05_streamlit_app_layout_and_tabs(self):
        """Verify app.py structure, dark theme CSS, tabs, and dual-column dashboard."""
        self.assertTrue(os.path.exists(self.app_path))
        with open(self.app_path, "r", encoding="utf-8") as f:
            app_code = f.read()

        # Check 3 tabs
        self.assertIn("Live Translation & 3D Playback", app_code)
        self.assertIn("Research Benchmarks & Model Evaluation", app_code)
        self.assertIn("Indian Sign Language (ISL) Dictionary", app_code)

        # Check layout columns
        self.assertIn("col_input, col_avatar", app_code)

        # Check styling classes
        self.assertIn("gloss-ribbon", app_code)
        self.assertIn("gloss-pill", app_code)
        self.assertIn("status-badge-neural", app_code)
        self.assertIn("status-badge-rule", app_code)

    def test_06_complete_pipeline_to_avatar_data_contract(self):
        """Verify pipeline execution produces data compatible with 3D avatar rendering."""
        pipeline = SpeechToISLPipeline()
        result = pipeline.process("Where is the library?")

        self.assertTrue(result["success"])
        self.assertIn("gloss_sequence", result)
        self.assertIn("signs_timeline", result)
        self.assertIn("translation_source", result)
        self.assertGreater(len(result["gloss_sequence"]), 0)
        self.assertGreater(len(result["signs_timeline"]), 0)

        # Verify each timeline step contains kinematics keys
        for step in result["signs_timeline"]:
            self.assertIn("gloss", step)
            self.assertIn("handshape", step)
            self.assertIn("location", step)
            self.assertIn("movement", step)
            self.assertIn("has_validated_anim", step)
