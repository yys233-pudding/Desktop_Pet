import json
import os
import tempfile
import time
import unittest

from pi.comm.pi_post import build_sensor_data, load_emotion_state


class VisionJsonBridgeTests(unittest.TestCase):
    def _write_json(self, payload):
        directory = tempfile.TemporaryDirectory()
        path = os.path.join(directory.name, "latest_emotion.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        self.addCleanup(directory.cleanup)
        return path

    def test_reads_fresh_deepface_record(self):
        path = self._write_json({
            "timestamp": time.time(),
            "dominant_emotion": "happy",
            "emotions": {"happy": 95.5, "neutral": 4.5},
            "face_detected": True,
        })

        self.assertEqual(load_emotion_state(path), {
            "emotion": "happy",
            "confidence": 0.955,
            "face_detected": True,
        })

    def test_history_array_uses_last_record(self):
        path = self._write_json([
            {
                "timestamp": time.time(),
                "dominant_emotion": "sad",
                "emotions": {"sad": 90.0},
            },
            {
                "timestamp": time.time(),
                "dominant_emotion": "fear",
                "emotions": {"fear": 82.0},
            },
        ])

        state = load_emotion_state(path)
        self.assertEqual(state["emotion"], "fear")
        self.assertAlmostEqual(state["confidence"], 0.82)
        self.assertTrue(state["face_detected"])

    def test_missing_or_stale_file_falls_back_safely(self):
        self.assertEqual(
            load_emotion_state("/path/that/does/not/exist.json"),
            {"emotion": "neutral", "confidence": 0.0, "face_detected": False},
        )

        stale_path = self._write_json({
            "timestamp": time.time() - 60,
            "dominant_emotion": "angry",
            "emotions": {"angry": 99.0},
        })
        self.assertEqual(
            load_emotion_state(stale_path, max_age_seconds=30),
            {"emotion": "neutral", "confidence": 0.0, "face_detected": False},
        )

    def test_build_sensor_data_uses_camera_emotion(self):
        path = self._write_json({
            "timestamp": time.time(),
            "dominant_emotion": "surprise",
            "emotions": {"surprise": 75.0},
            "face_detected": True,
        })

        data = build_sensor_data(path)
        self.assertEqual(data["emotion"]["emotion"], "surprise")
        self.assertEqual(data["emotion"]["confidence"], 0.75)
        self.assertTrue(data["emotion"]["face_detected"])
        self.assertIsNone(data["voice"]["last_command"])


if __name__ == "__main__":
    unittest.main()
