from __future__ import annotations

import unittest

from soulin_mapper import SoulinMapper, generate_digidogs_3d_demo, generate_dog_trot_turn_demo
from soulin_mapper.mapper import MapperConfig
from soulin_mapper.schemas import AP10K_KEYPOINT_NAMES


class SoulinMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = SoulinMapper()
        self.sequence = generate_dog_trot_turn_demo(frame_count=45)

    def test_demo_sequence_maps_all_frames(self) -> None:
        output = self.mapper.map_sequence(self.sequence, include_debug=True)
        self.assertEqual(output["frame_count"], len(self.sequence["frames"]))
        self.assertEqual(len(output["frames"]), len(self.sequence["frames"]))
        self.assertTrue(any(abs(frame["neck_yaw"]) > 0.05 for frame in output["frames"]))
        self.assertTrue(
            any(abs(frame["left_wheel_cmd"] - frame["right_wheel_cmd"]) > 0.01 for frame in output["frames"])
        )

    def test_actuator_limits_are_respected(self) -> None:
        config = MapperConfig()
        output = self.mapper.map_sequence(self.sequence)
        for frame in output["frames"]:
            self.assertLessEqual(abs(frame["neck_yaw"]), config.max_neck_yaw + 1e-6)
            self.assertLessEqual(abs(frame["neck_pitch"]), config.max_neck_pitch + 1e-6)
            self.assertLessEqual(abs(frame["left_eye_yaw"]), config.max_eye_yaw + 1e-6)
            self.assertLessEqual(abs(frame["right_eye_yaw"]), config.max_eye_yaw + 1e-6)
            self.assertLessEqual(abs(frame["left_eye_pitch"]), config.max_eye_pitch + 1e-6)
            self.assertLessEqual(abs(frame["left_wheel_cmd"]), 1.0 + 1e-6)
            self.assertLessEqual(abs(frame["right_wheel_cmd"]), 1.0 + 1e-6)
            self.assertLessEqual(abs(frame["left_wing"]), config.max_wing_angle + 1e-6)
            self.assertLessEqual(abs(frame["right_wing"]), config.max_wing_angle + 1e-6)

    def test_list_based_ap10k_input_is_supported(self) -> None:
        list_sequence = {
            "schema": "ap10k",
            "fps": self.sequence["fps"],
            "keypoint_names": AP10K_KEYPOINT_NAMES,
            "frames": [],
        }
        for frame in self.sequence["frames"]:
            ordered = [frame["keypoints"].get(name, [0.0, 0.0, 0.0]) for name in AP10K_KEYPOINT_NAMES]
            list_sequence["frames"].append({"t": frame["t"], "keypoints": ordered})

        output = self.mapper.map_sequence(list_sequence)
        self.assertEqual(output["frame_count"], len(self.sequence["frames"]))

    def test_missing_eyes_falls_back_to_nose_and_neck(self) -> None:
        sequence = generate_dog_trot_turn_demo(frame_count=20)
        for frame in sequence["frames"]:
            frame["keypoints"].pop("left_eye", None)
            frame["keypoints"].pop("right_eye", None)

        output = self.mapper.map_sequence(sequence)
        self.assertEqual(output["frame_count"], 20)
        self.assertTrue(any(abs(frame["neck_yaw"]) > 0.01 for frame in output["frames"]))

    def test_digidogs_3d_sequence_is_supported(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=24)
        output = self.mapper.map_sequence(sequence, include_debug=True)
        self.assertEqual(output["frame_count"], 24)
        self.assertTrue(any(abs(frame["neck_yaw"]) > 0.01 for frame in output["frames"]))
        self.assertTrue(any(abs(frame["left_wheel_cmd"] - frame["right_wheel_cmd"]) > 0.001 for frame in output["frames"]))


if __name__ == "__main__":
    unittest.main()
