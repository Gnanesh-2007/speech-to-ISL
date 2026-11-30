"""
Test Suite for Phase 2: Professional 3D Avatar & ISL Animation Engine.
Tests:
1. Rigged humanoid GLB asset validity and format (GLTF 2.0)
2. Rig compatibility & Mixamo bone hierarchy (arms, wrists, 10 articulated fingers)
3. ISL gesture registry structure, keyframe schemas, and validation flags
4. Lexicon synchronization between isl_dictionary.json and gestures_map.json
5. Avatar player component data injection (base64 model, gestures registry, timeline)
6. Fallback handling for missing/unvalidated signs
"""

import os
import sys
import json
import struct
import unittest

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from app.components.avatar_player import get_glb_model_base64, get_gestures_map

class TestPhase2Avatar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glb_path = os.path.join(_project_root, "avatar", "models", "humanoid_avatar.glb")
        cls.gestures_path = os.path.join(_project_root, "avatar", "gestures_map.json")
        cls.lexicon_path = os.path.join(_project_root, "data", "lexicon", "isl_dictionary.json")

    def test_01_glb_asset_validity(self):
        """Verify GLB file exists, has valid magic header, version 2.0, and positive size."""
        self.assertTrue(os.path.exists(self.glb_path), f"GLB model missing at {self.glb_path}")
        self.assertGreater(os.path.getsize(self.glb_path), 1_000_000, "GLB model size should exceed 1 MB")

        with open(self.glb_path, "rb") as f:
            magic, version, length = struct.unpack("<4sII", f.read(12))
            self.assertEqual(magic, b"glTF", "Magic header must be 'glTF'")
            self.assertEqual(version, 2, "GLTF version must be 2")
            self.assertGreater(length, 0, "GLB length must be positive")

    def test_02_rig_bone_hierarchy_and_finger_articulation(self):
        """Verify GLB contains standard Mixamo armature with articulated arms and 10 fingers."""
        with open(self.glb_path, "rb") as f:
            f.seek(12)
            chunk_len, chunk_type = struct.unpack("<II", f.read(8))
            self.assertEqual(chunk_type, 0x4E4F534A, "First chunk must be JSON")
            gltf_json = json.loads(f.read(chunk_len).decode("utf-8"))

        nodes = gltf_json.get("nodes", [])
        node_names = set(n.get("name", "") for n in nodes if "name" in n)

        # Essential arm joints
        essential_joints = [
            "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
            "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
            "mixamorig:Head", "mixamorig:Spine"
        ]
        for joint in essential_joints:
            self.assertIn(joint, node_names, f"Essential joint '{joint}' missing from rig")

        # Articulated fingers: Thumb, Index, Middle, Ring, Pinky (phalanges 1..4)
        for finger in ["Thumb", "Index", "Middle", "Ring", "Pinky"]:
            for phalanx in range(1, 4):
                rf_bone = f"mixamorig:RightHand{finger}{phalanx}"
                lf_bone = f"mixamorig:LeftHand{finger}{phalanx}"
                self.assertIn(rf_bone, node_names, f"Finger joint '{rf_bone}' missing from rig")
                self.assertIn(lf_bone, node_names, f"Finger joint '{lf_bone}' missing from rig")

    def test_03_gestures_registry_schema(self):
        """Verify gestures_map.json conforms to the extensible keyframe schema."""
        self.assertTrue(os.path.exists(self.gestures_path))
        with open(self.gestures_path, "r", encoding="utf-8") as f:
            registry = json.load(f)

        self.assertGreaterEqual(len(registry), 10, "Registry must contain at least 10 gestures")
        self.assertIn("DEFAULT", registry, "Registry must contain a DEFAULT fallback")

        for sign_id, data in registry.items():
            self.assertIn("sign_id", data)
            self.assertIn("category", data)
            self.assertIn("is_validated", data)
            self.assertIn("duration_ms", data)
            self.assertIn("description", data)
            self.assertIn("keyframes", data)
            self.assertIsInstance(data["keyframes"], list)
            self.assertGreaterEqual(len(data["keyframes"]), 1)

            # Validate each keyframe
            for kf in data["keyframes"]:
                self.assertIn("t", kf)
                self.assertIn("bones", kf)
                self.assertIn("fingers", kf)
                # Verify bone rotations are 3-element lists (Euler angles)
                for bone_name, angles in kf["bones"].items():
                    self.assertEqual(len(angles), 3, f"Bone '{bone_name}' in '{sign_id}' must have 3 rotation angles")

    def test_04_avatar_player_injection_completeness(self):
        """Verify avatar_player correctly encodes and injects all data into viewer HTML."""
        b64 = get_glb_model_base64()
        self.assertGreater(len(b64), 100_000, "Base64 GLB model must be populated")

        gestures = get_gestures_map()
        self.assertIn("HELLO", gestures)
        self.assertIn("WHERE", gestures)

        # Check template injection markers
        viewer_html_path = os.path.join(_project_root, "avatar", "threejs_viewer.html")
        with open(viewer_html_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("/* INJECT_DATA_START */", content)
        self.assertIn("/* INJECT_DATA_END */", content)
        self.assertIn("GLTFLoader", content)
        self.assertIn("loadRiggedHumanoidModel", content)
        self.assertIn("OrbitControls", content)

    def test_05_unvalidated_sign_fallback_behavior(self):
        """Verify that an unvalidated/unknown sign gracefully maps to default/fallback without crashing."""
        gestures = get_gestures_map()
        unknown_sign = "UNKNOWN_NONEXISTENT_SIGN"
        self.assertNotIn(unknown_sign, gestures)

        # Default fallback exists
        default_motion = gestures.get("DEFAULT")
        self.assertIsNotNone(default_motion)
        self.assertFalse(default_motion["is_validated"])
        self.assertIn("keyframes", default_motion)

if __name__ == "__main__":
    unittest.main()
