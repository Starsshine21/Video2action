from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from soulin_mapper import ActionCommandMapper, generate_digidogs_3d_demo, load_digidogs_sequence
from soulin_mapper.liftpose3d import (
    DIGIDOGS_RAW_41_KEYPOINT_NAMES,
    LIFTPOSE3D_DOG_KEYPOINT_NAMES,
    export_digidogs_liftpose_dataset,
    load_digidogs_liftpose_pair,
    load_liftpose3d_sequence,
)


class LiftPose3DAdapterTests(unittest.TestCase):
    @staticmethod
    def _raw_points(frame_index: int) -> list[list[float]]:
        offset = frame_index * 0.02
        points = [[0.0, 0.0, 0.0] for _ in range(41)]
        points[3] = [0.2, 0.24, 0.0]
        points[4] = [0.3, 0.34, 0.0]
        points[8] = [0.55, 0.55 + offset, 0.0]
        points[9] = [0.65, 0.65 + offset, 0.0]
        points[10] = [0.75, 0.75 + offset, 0.0]

        points[11] = [0.1, 0.3, 0.42]
        points[12] = [0.0, 0.28, 0.42]
        points[13] = [-0.1, 0.18, 0.42]
        points[14] = [-0.2, 0.40 + offset, 0.42]
        points[15] = [-0.3, 0.42 + offset, 0.42]
        points[16] = [-0.4, 0.45 + offset, 0.42]

        points[17] = [0.1, 0.3, -0.42]
        points[18] = [0.0, 0.28, -0.42]
        points[19] = [-0.1, 0.18, -0.42]
        points[20] = [-0.2, 0.38 - offset, -0.42]
        points[21] = [-0.3, 0.40 - offset, -0.42]
        points[22] = [-0.4, 0.43 - offset, -0.42]

        points[23] = [0.0, -0.1, 0.35]
        points[24] = [0.1, -0.2, 0.35]
        points[25] = [0.2, -0.3 - offset, 0.35]
        points[26] = [0.25, -0.4 - offset, 0.35]
        points[27] = [0.3, -0.45 - offset, 0.35]

        points[28] = [0.0, -0.1, -0.35]
        points[29] = [0.1, -0.2, -0.35]
        points[30] = [0.2, -0.3 + offset, -0.35]
        points[31] = [0.25, -0.4 + offset, -0.35]
        points[32] = [0.3, -0.45 + offset, -0.35]
        return points

    @classmethod
    def _write_raw_sequence(cls, root: Path, frame_count: int = 2) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "MotionSequence.bvh").write_text("MOTION\nFrame Time: 0.05\n", encoding="utf-8")

        lines_2d: list[str] = []
        lines_3d: list[str] = []
        for frame_index in range(frame_count):
            points = cls._raw_points(frame_index)
            lines_2d.append(f"Frame #: {frame_index}")
            lines_3d.append(f"Frame #: {frame_index}")
            for name, (x, y, z) in zip(DIGIDOGS_RAW_41_KEYPOINT_NAMES, points, strict=True):
                if frame_index == 0 and name == "SKEL_Neck0":
                    lines_2d.append(f'"{name}" : [-1,-1,True,False],')
                    lines_3d.append("-1,-1,-1")
                    continue
                px = 640.0 + 180.0 * x - 40.0 * z
                py = 360.0 - 180.0 * y
                lines_2d.append(f'"{name}" : [{px:.4f},{py:.4f},False,False],')
                lines_3d.append(f"{x:.6f},{y:.6f},{z:.6f}")
            lines_2d.append("------------------")
            lines_3d.append("------------------")

        (root / "2DCoordinates.log").write_text("\n".join(lines_2d) + "\n", encoding="utf-8")
        (root / "3DCoordinates.log").write_text("\n".join(lines_3d) + "\n", encoding="utf-8")

    def test_pair_loader_converts_raw_digidogs_logs_to_liftpose_canonical_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            seq_dir = Path(tmp_dir) / "00051"
            self._write_raw_sequence(seq_dir)
            paired = load_digidogs_liftpose_pair(seq_dir, name="liftpose_pair")

        self.assertEqual(paired["source_dataset"], "DigiDogs")
        self.assertEqual(paired["name"], "liftpose_pair")
        self.assertEqual(paired["keypoint_names"], LIFTPOSE3D_DOG_KEYPOINT_NAMES)
        self.assertEqual(len(paired["frames"]), 2)
        frame0 = paired["frames"][0]
        self.assertIn("neck", frame0["keypoints2d"])
        self.assertIn("left_front_paw", frame0["keypoints3d"])
        self.assertIn("right_back_paw", frame0["keypoints3d"])
        self.assertEqual(len(frame0["keypoints3d"]["nose"]), 4)

    def test_export_dataset_writes_npz_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            seq_dir = Path(tmp_dir) / "00051"
            self._write_raw_sequence(seq_dir)
            output = Path(tmp_dir) / "liftpose_digidogs.npz"
            summary = export_digidogs_liftpose_dataset([seq_dir], output)

            with np.load(output, allow_pickle=False) as packaged:
                self.assertEqual(packaged["positions_2d"].shape, (2, len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), 2))
                self.assertEqual(packaged["positions_3d"].shape, (2, len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), 3))
                self.assertEqual(packaged["visibility"].shape, (2, len(LIFTPOSE3D_DOG_KEYPOINT_NAMES)))

            metadata = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["frame_count"], 2)
        self.assertEqual(metadata["root_names"], ["neck", "root_tail"])
        self.assertIn("left_front_paw", metadata["joint_valid_counts"])

    def test_liftpose3d_npz_can_reenter_pet_action_pipeline(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=8)
        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "digidogs_demo.json"
            source.write_text(json.dumps(sequence), encoding="utf-8")
            canonical = load_digidogs_sequence(source, fps=sequence["fps"])

            positions = np.full((len(canonical["frames"]), len(LIFTPOSE3D_DOG_KEYPOINT_NAMES), 3), np.nan, dtype=np.float32)
            frame_times = []
            for frame_index, frame in enumerate(canonical["frames"]):
                frame_times.append(float(frame["t"]))
                keypoints = frame["keypoints"]
                for joint_index, joint_name in enumerate(LIFTPOSE3D_DOG_KEYPOINT_NAMES):
                    point = keypoints.get(joint_name)
                    if point is None:
                        continue
                    positions[frame_index, joint_index] = np.asarray(point[:3], dtype=np.float32)

            lifted_path = Path(tmp_dir) / "lifted_demo.npz"
            np.savez_compressed(
                lifted_path,
                positions_3d=positions,
                joint_names=np.asarray(LIFTPOSE3D_DOG_KEYPOINT_NAMES),
                frame_times=np.asarray(frame_times, dtype=np.float32),
            )

            lifted = load_liftpose3d_sequence(lifted_path, name="lifted_demo")
            exported = ActionCommandMapper().export_sequence(lifted)

        self.assertEqual(lifted["source_dataset"], "LiftPose3D")
        self.assertIn("look:", exported["channels"]["look"])
        self.assertIn("waveleft:", exported["channels"]["waveleft"])
        self.assertIn("waveright:", exported["channels"]["waveright"])


if __name__ == "__main__":
    unittest.main()
