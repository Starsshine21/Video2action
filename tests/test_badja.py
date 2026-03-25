from __future__ import annotations

import unittest

from soulin_mapper.badja import load_badja_sequence
from soulin_mapper.mapper import SoulinMapper


class BadjaAdapterTests(unittest.TestCase):
    def test_rs_dog_loads_into_generic_sequence(self) -> None:
        sequence = load_badja_sequence("data/badja/rs_dog.json", fps=10.0)
        self.assertEqual(sequence["source_dataset"], "BADJA")
        self.assertEqual(sequence["fps"], 10.0)
        self.assertEqual(len(sequence["frames"]), 201)
        self.assertIn("nose", sequence["frames"][0]["keypoints"])
        self.assertIn("neck", sequence["frames"][0]["keypoints"])
        self.assertIn("root_tail", sequence["frames"][0]["keypoints"])

    def test_badja_sequence_maps_to_soulin(self) -> None:
        sequence = load_badja_sequence("data/badja/cat_jump.json", fps=8.0)
        output = SoulinMapper().map_sequence(sequence)
        self.assertEqual(output["frame_count"], len(sequence["frames"]))
        self.assertTrue(any(abs(frame["neck_yaw"]) > 0.05 for frame in output["frames"]))


if __name__ == "__main__":
    unittest.main()
