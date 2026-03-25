from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from soulin_mapper import generate_digidogs_3d_demo, load_digidogs_sequence


class DigiDogsLoaderTests(unittest.TestCase):
    def test_loader_converts_digidogs_sequence_to_canonical_3d_keypoints(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=6)
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "digidogs_demo.json"
            source.write_text(json.dumps(sequence), encoding="utf-8")
            loaded = load_digidogs_sequence(source, fps=sequence["fps"])

        self.assertEqual(loaded["source_dataset"], "DigiDogs")
        self.assertEqual(len(loaded["frames"]), 6)

        frame0 = loaded["frames"][0]["keypoints"]
        self.assertIn("left_shoulder", frame0)
        self.assertIn("left_elbow", frame0)
        self.assertIn("left_front_paw", frame0)
        self.assertIn("nose", frame0)
        self.assertEqual(len(frame0["nose"]), 4)

    def test_loader_accepts_raw_release_json_plus_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            seq_dir = root / "00051"
            image_dir = seq_dir / "images"
            image_dir.mkdir(parents=True)
            (image_dir / "img_00001.tiff").write_bytes(b"fake")
            (seq_dir / "MotionSequence.bvh").write_text("MOTION\nFrame Time: 0.03333334\n", encoding="utf-8")

            points = [[0.0, 0.0, 0.0] for _ in range(41)]
            points[3] = [0.2, 0.25, 0.0]
            points[4] = [0.3, 0.35, 0.0]
            points[8] = [0.55, 0.55, 0.0]
            points[9] = [0.65, 0.65, 0.0]
            points[10] = [0.75, 0.75, 0.0]

            # Forelimb chains in the raw 41-point format.
            points[11] = [0.1, 0.3, 0.4]
            points[12] = [0.0, 0.28, 0.4]
            points[13] = [-0.1, 0.18, 0.4]
            points[14] = [-0.2, 0.4, 0.4]
            points[15] = [-0.3, 0.42, 0.4]
            points[16] = [-0.4, 0.45, 0.4]

            points[17] = [0.1, 0.3, -0.4]
            points[18] = [0.0, 0.28, -0.4]
            points[19] = [-0.1, 0.18, -0.4]
            points[20] = [-0.2, 0.4, -0.4]
            points[21] = [-0.3, 0.42, -0.4]
            points[22] = [-0.4, 0.45, -0.4]

            # Hindlimb chains in the raw 41-point format.
            points[23] = [0.0, -0.1, 0.35]
            points[24] = [0.1, -0.2, 0.35]
            points[25] = [0.2, -0.3, 0.35]
            points[26] = [0.25, -0.4, 0.35]
            points[27] = [0.3, -0.45, 0.35]

            points[28] = [0.0, -0.1, -0.35]
            points[29] = [0.1, -0.2, -0.35]
            points[30] = [0.2, -0.3, -0.35]
            points[31] = [0.25, -0.4, -0.35]
            points[32] = [0.3, -0.45, -0.35]

            lines = ["Frame #: 0"]
            for x, y, z in points:
                lines.append(f"{x},{y},{z}")
            lines.append("------------------")
            (seq_dir / "3DCoordinates.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

            raw_json = {
                "info": {"description": "raw"},
                "images": [{"id": 1, "file_name": "img_00001.tiff"}],
                "annotations": [{"img_id": 1, "keypoints": [0.0] * (41 * 3), "num_keypoints": 41}],
                "categories": [],
                "licenses": [],
            }
            source = root / "00051.json"
            source.write_text(json.dumps(raw_json), encoding="utf-8")

            loaded = load_digidogs_sequence(source, name="raw_release")

        self.assertEqual(loaded["source_dataset"], "DigiDogs")
        self.assertEqual(loaded["name"], "raw_release")
        self.assertEqual(len(loaded["frames"]), 1)
        frame0 = loaded["frames"][0]["keypoints"]
        self.assertIn("neck", frame0)
        self.assertIn("left_shoulder", frame0)
        self.assertIn("right_shoulder", frame0)
        self.assertIn("left_front_paw", frame0)
        self.assertIn("right_front_paw", frame0)
        self.assertIn("nose", frame0)
        self.assertIn("root_tail", frame0)
        self.assertGreater(frame0["left_front_paw"][1], frame0["left_shoulder"][1])
        self.assertGreater(frame0["right_front_paw"][1], frame0["right_shoulder"][1])
        self.assertLess(frame0["left_back_paw"][1], frame0["left_hip"][1])
        self.assertLess(frame0["right_back_paw"][1], frame0["right_hip"][1])


if __name__ == "__main__":
    unittest.main()
