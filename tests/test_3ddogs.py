from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from soulin_mapper import load_3ddogs_optical_sequence


class ThreeDDogsLoaderTests(unittest.TestCase):
    def test_loader_parses_optical_txt_into_canonical_sequence(self) -> None:
        marker_names = [
            "poll",
            "withers",
            "sacrum",
            "l_shdr",
            "l_elb",
            "l_meta_carp",
            "r_shdr",
            "r_elb",
            "r_meta_carp",
            "l_iliac",
            "l_stifle",
            "l_meta_tars",
            "r_iliac",
            "r_stifle",
            "r_meta_tars",
        ]
        frame0 = [
            0.1, 0.2, 0.3,
            0.0, 0.0, 0.0,
            0.0, -0.2, -0.1,
            0.0, -0.4, -0.2,
            0.5, 0.0, 0.0,
            0.6, -0.2, -0.1,
            0.8, -0.4, -0.2,
            0.0, -0.6, -0.2,
            0.0, -0.9, -0.3,
            0.0, -1.1, -0.4,
            0.6, -0.6, -0.2,
            0.6, -0.9, -0.3,
            0.6, -1.1, -0.4,
            0.7, -0.6, -0.2,
            0.7, -0.9, -0.3,
        ]
        frame1 = [
            0.2, 0.25, 0.35,
            0.0, 0.02, 0.0,
            0.0, -0.18, -0.1,
            0.0, -0.36, -0.2,
            0.5, 0.01, 0.0,
            0.6, -0.19, -0.1,
            0.8, -0.38, -0.2,
            0.0, -0.58, -0.2,
            0.0, -0.88, -0.3,
            0.0, -1.08, -0.4,
            0.6, -0.59, -0.2,
            0.6, -0.89, -0.3,
            0.6, -1.09, -0.4,
            0.7, -0.59, -0.2,
            0.7, -0.89, -0.3,
        ]
        optical_text = "\n".join(
            [
                "fps 60.000000",
                "frame_numbering_ref pass_start",
                "alignment_ref rgbd_gbl_ref",
                "frame_num " + " ".join(marker_names),
                "0 " + " ".join(str(value) for value in frame0),
                "1 " + " ".join(str(value) for value in frame1),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            source = Path(tmp_dir) / "optical_sync_align_d_demo_t1_a.txt"
            source.write_text(optical_text, encoding="utf-8")

            sequence = load_3ddogs_optical_sequence(source)

        self.assertEqual(sequence["source_dataset"], "3DDogs")
        self.assertEqual(sequence["fps"], 60.0)
        self.assertEqual(len(sequence["frames"]), 2)
        first_frame = sequence["frames"][0]
        self.assertEqual(first_frame["frame_num"], 0)
        self.assertIn("nose", first_frame["keypoints"])
        self.assertIn("neck", first_frame["keypoints"])
        self.assertIn("left_front_paw", first_frame["keypoints"])
        self.assertIn("right_back_paw", first_frame["keypoints"])


if __name__ == "__main__":
    unittest.main()
