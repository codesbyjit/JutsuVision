import unittest
import numpy as np
import json
import os
import sys
from mediapipe.tasks import python

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import deque


class TestJutsuSystem(unittest.TestCase):
    def setUp(self):
        self.hand_signs = [
            "Tiger",
            "Snake",
            "Ram",
            "Dragon",
            "Bird",
            "Ox",
            "Horse",
            "Monkey",
        ]
        self.combos = {
            "Fireball Jutsu": ["Snake", "Ram", "Tiger"],
            "Lightning Jutsu": ["Bird", "Tiger"],
            "Water Dragon": ["Dragon", "Horse", "Tiger"],
            "Shadow Clone": ["Monkey", "Ox", "Ram", "Tiger"],
        }
        self.jutsu_costs = {
            "Fireball Jutsu": 30,
            "Lightning Jutsu": 25,
            "Water Dragon": 35,
            "Shadow Clone": 50,
            "Fire Tornado": 60,
            "Storm Dragon": 70,
        }

    def test_hand_signs_count(self):
        self.assertEqual(len(self.hand_signs), 8)

    def test_combo_sequences(self):
        for combo, seq in self.combos.items():
            self.assertGreaterEqual(len(seq), 2)
            self.assertTrue(all(s in self.hand_signs for s in seq))

    def test_chakra_costs(self):
        for jutsu, cost in self.jutsu_costs.items():
            self.assertGreater(cost, 0)
            self.assertLessEqual(cost, 100)

    def test_sequence_matching(self):
        sequence = deque(["Snake", "Ram", "Tiger"], maxlen=4)
        self.assertIn("Snake", list(sequence))
        self.assertIn("Ram", list(sequence))
        self.assertIn("Tiger", list(sequence))

    def test_landmark_extraction(self):
        landmarks = np.random.rand(63)
        self.assertEqual(len(landmarks), 63)
        self.assertEqual(len(landmarks), 21 * 3)

    def test_fusion_combos(self):
        fusion_combos = {
            "Fire Tornado": {"jutsu1": "Fireball Jutsu", "jutsu2": "Wind Jutsu"},
            "Storm Dragon": {"jutsu1": "Lightning Jutsu", "jutsu2": "Water Dragon"},
        }

        self.assertIn("Fire Tornado", fusion_combos)
        self.assertIn("Storm Dragon", fusion_combos)
        self.assertEqual(fusion_combos["Fire Tornado"]["jutsu1"], "Fireball Jutsu")

    def test_chakra_regeneration(self):
        chakra = 50
        regen_rate = 0.5
        delta = 1.0

        chakra = min(100, chakra + regen_rate * delta)
        self.assertEqual(chakra, 50.5)

        chakra = min(100, chakra + regen_rate * delta)
        self.assertEqual(chakra, 51.0)

    def test_chakra_depletion(self):
        chakra = 100
        cost = 30

        chakra -= cost
        self.assertEqual(chakra, 70)

        chakra -= cost
        self.assertEqual(chakra, 40)

        chakra -= cost
        self.assertEqual(chakra, 10)

        chakra -= cost
        self.assertEqual(chakra, -20)

    def test_websocket_data_format(self):
        data = {"jutsu": "Fireball Jutsu", "sequence": ["Snake", "Ram", "Tiger"]}

        json_str = json.dumps(data)
        parsed = json.loads(json_str)

        self.assertEqual(parsed["jutsu"], "Fireball Jutsu")
        self.assertEqual(parsed["sequence"], ["Snake", "Ram", "Tiger"])

    def test_model_input_shape(self):
        expected_features = 63

        sample = np.random.rand(expected_features)
        self.assertEqual(len(sample), expected_features)

        batch = np.random.rand(10, expected_features)
        self.assertEqual(batch.shape[1], expected_features)

    def test_combo_detection(self):
        def check_combo(sequence, combos):
            seq_list = list(sequence)
            for combo_name, combo_seq in combos.items():
                if len(seq_list) >= len(combo_seq):
                    if seq_list[-len(combo_seq) :] == combo_seq:
                        return combo_name
            return None

        seq = deque(["Snake", "Ram", "Tiger"], maxlen=4)
        result = check_combo(seq, self.combos)
        self.assertEqual(result, "Fireball Jutsu")

        seq = deque(["Bird", "Tiger"], maxlen=4)
        result = check_combo(seq, self.combos)
        self.assertEqual(result, "Lightning Jutsu")

        seq = deque(["Random", "Sign"], maxlen=4)
        result = check_combo(seq, self.combos)
        self.assertIsNone(result)


class TestMediaPipeIntegration(unittest.TestCase):
    def test_mediapipe_hands_import(self):
        try:
            from mediapipe.tasks.python import vision

            self.assertIsNotNone(vision.HandLandmarker)
        except ImportError:
            self.skipTest("MediaPipe not installed")

    def test_mediapipe_hands_setup(self):
        try:
            from mediapipe.tasks.python import vision
            import tempfile
            import os

            model_path = "/tmp/hand_landmarker.task"
            if os.path.exists(model_path):
                base_options = python.BaseOptions(model_asset_path=model_path)
                options = vision.HandLandmarkerOptions(
                    base_options=base_options, num_hands=1
                )
                detector = vision.HandLandmarker.create_from_options(options)
                self.assertIsNotNone(detector)
            else:
                self.skipTest("Hand landmarker model not found")
        except ImportError:
            self.skipTest("MediaPipe not installed")


class TestOpenCVIntegration(unittest.TestCase):
    def test_opencv_import(self):
        try:
            import cv2

            self.assertIsNotNone(cv2)
        except ImportError:
            self.skipTest("OpenCV not installed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
