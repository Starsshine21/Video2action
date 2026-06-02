from __future__ import annotations

import re
import unittest

from soulin_mapper import (
    ActionCommandMapper,
    ActionCommandMapperConfig,
    generate_digidogs_3d_demo,
    generate_dog_trot_turn_demo,
    load_badja_sequence,
)
from soulin_mapper.action_commands import CommandFrame, HumanPoseFeatures
from soulin_mapper.mapper import Keypoint, PoseFeatures


class ActionCommandMapperTests(unittest.TestCase):
    @staticmethod
    def _generate_human_raise_hand_sequence(frame_count: int = 20) -> dict:
        frames = []
        fps = 10.0
        for index in range(frame_count):
            phase = index / max(frame_count - 1, 1)
            left_wrist_y = 0.15 + phase * 0.95
            right_wrist_y = -0.45
            left_wrist_z = 0.12 + phase * 0.18
            nose_x = -0.03 + phase * 0.06
            frames.append(
                {
                    "t": round(index / fps, 6),
                    "keypoints": {
                        "nose": [nose_x, 0.92, 0.18, 1.0],
                        "left_eye": [-0.05, 0.95, 0.16, 1.0],
                        "right_eye": [0.05, 0.95, 0.16, 1.0],
                        "left_ear": [-0.11, 0.93, 0.13, 1.0],
                        "right_ear": [0.11, 0.93, 0.13, 1.0],
                        "left_shoulder": [-0.22, 0.45, 0.02, 1.0],
                        "right_shoulder": [0.22, 0.45, 0.02, 1.0],
                        "left_elbow": [-0.25, 0.30 + phase * 0.45, 0.06 + phase * 0.1, 1.0],
                        "right_elbow": [0.26, 0.07, -0.02, 1.0],
                        "left_wrist": [-0.28, left_wrist_y, left_wrist_z, 1.0],
                        "right_wrist": [0.32, right_wrist_y, -0.04, 1.0],
                        "left_hip": [-0.16, -0.42, 0.0, 1.0],
                        "right_hip": [0.16, -0.42, 0.0, 1.0],
                    },
                }
            )
        return {
            "name": "human_raise_hand",
            "schema": "human_pose_3d",
            "fps": fps,
            "frames": frames,
        }

    @staticmethod
    def _make_human_pose_features(**overrides: float | tuple[float, float, float] | None) -> HumanPoseFeatures:
        defaults = {
            "timestamp": 0.0,
            "torso_length": 1.0,
            "torso_center": (0.0, 0.5, 0.0),
            "forward_axis": (0.0, 0.0, 1.0),
            "side_axis": (1.0, 0.0, 0.0),
            "up_axis": (0.0, 1.0, 0.0),
            "head_yaw": 0.0,
            "head_roll": 0.0,
            "head_lift": 0.25,
            "left_forward": 0.0,
            "right_forward": 0.0,
            "left_lift": 0.0,
            "right_lift": 0.0,
            "left_raise": 0.0,
            "right_raise": 0.0,
            "left_forearm_lift": 0.0,
            "right_forearm_lift": 0.0,
            "left_bend": 20.0,
            "right_bend": 20.0,
            "arm_asymmetry": 0.0,
        }
        defaults.update(overrides)
        return HumanPoseFeatures(**defaults)

    def test_demo_sequence_exports_channels(self) -> None:
        exported = ActionCommandMapper().export_sequence(generate_dog_trot_turn_demo(frame_count=40))
        self.assertIn("look:", exported["channels"]["look"])
        self.assertIn("waveleft:", exported["channels"]["waveleft"])
        self.assertIn("waveright:", exported["channels"]["waveright"])
        lines = exported["parser_ready_text"].splitlines()
        first_line = lines[0]
        self.assertRegex(first_line, r"^-?\d+\.\d+:-?\d+\.\d+:-?\d+\.\d+:-?\d+\.\d+$")
        self.assertEqual(lines[4], "empty")
        self.assertEqual(lines[5], "straight")
        self.assertIn("navigation", exported)
        self.assertIn("x", exported["navigation"])
        self.assertIn("z", exported["navigation"])
        self.assertIn("speed", exported["navigation"])
        self.assertIn("wait", exported["channels"])
        self.assertEqual(exported["channels"]["wait"], "")

    def test_badja_sequence_exports_multiple_segments(self) -> None:
        sequence = load_badja_sequence("data/badja/rs_dog.json", fps=10.0)
        exported = ActionCommandMapper().export_sequence(sequence)
        self.assertGreater(len(exported["segments"]["look"]), 3)
        self.assertGreater(len(exported["segments"]["waveleft"]), 3)
        self.assertGreater(len(exported["segments"]["waveright"]), 3)

    def test_digidogs_3d_sequence_exports_channels(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=30)
        exported = ActionCommandMapper().export_sequence(sequence)
        self.assertIn("look:", exported["channels"]["look"])
        self.assertIn("waveleft:", exported["channels"]["waveleft"])
        self.assertIn("waveright:", exported["channels"]["waveright"])
        self.assertIsInstance(exported["navigation"]["speed"], float)

    def test_export_can_disable_navigation(self) -> None:
        sequence = generate_dog_trot_turn_demo(frame_count=24)
        exported = ActionCommandMapper(
            ActionCommandMapperConfig(
                emit_navigation=False,
            )
        ).export_sequence(sequence)
        lines = exported["parser_ready_text"].splitlines()
        self.assertEqual(lines[0], "empty")
        self.assertEqual(exported["navigation"]["x"], 0.0)
        self.assertEqual(exported["navigation"]["z"], 0.0)
        self.assertEqual(exported["navigation"]["speed"], 0.0)
        self.assertFalse(exported["navigation_enabled"])

    def test_stable_strategy_exports_metadata_and_channels(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=30)
        exported = ActionCommandMapper(
            ActionCommandMapperConfig(
                mapping_strategy="stable",
                emit_navigation=False,
            )
        ).export_sequence(sequence)
        self.assertEqual(exported["mapping_strategy"], "stable")
        self.assertEqual(exported["parser_ready_text"].splitlines()[0], "empty")
        self.assertIn("look:", exported["channels"]["look"])
        self.assertIn("waveleft:", exported["channels"]["waveleft"])
        self.assertIn("waveright:", exported["channels"]["waveright"])

    def test_playful_strategy_exports_distinct_style(self) -> None:
        sequence = generate_digidogs_3d_demo(frame_count=30)
        direct = ActionCommandMapper(
            ActionCommandMapperConfig(
                mapping_strategy="direct",
                emit_navigation=False,
            )
        ).export_sequence(sequence)
        playful = ActionCommandMapper(
            ActionCommandMapperConfig(
                mapping_strategy="playful",
                emit_navigation=False,
            )
        ).export_sequence(sequence)
        self.assertEqual(playful["mapping_strategy"], "playful")
        self.assertEqual(playful["parser_ready_text"].splitlines()[0], "empty")
        self.assertIn("look:", playful["channels"]["look"])
        self.assertIn("waveleft:", playful["channels"]["waveleft"])
        self.assertIn("waveright:", playful["channels"]["waveright"])
        self.assertNotEqual(playful["channels"]["look"], direct["channels"]["look"])

    def test_human_sequence_exports_same_text_format(self) -> None:
        sequence = self._generate_human_raise_hand_sequence()
        exported = ActionCommandMapper(
            ActionCommandMapperConfig(
                mapping_strategy="stable",
                emit_navigation=False,
            )
        ).export_sequence(sequence)
        lines = exported["parser_ready_text"].splitlines()
        self.assertEqual(lines[0], "empty")
        self.assertTrue(lines[1].startswith("look:"))
        self.assertTrue(lines[2].startswith("waveleft:"))
        self.assertTrue(lines[3].startswith("waveright:"))
        self.assertEqual(lines[5], "straight")

    def test_human_pose_extracts_upper_arm_and_forearm_separately(self) -> None:
        mapper = ActionCommandMapper(ActionCommandMapperConfig(emit_navigation=False))
        keypoints = {
            "nose": Keypoint(0.0, 1.1, 0.25, 1.0),
            "left_shoulder": Keypoint(-0.2, 0.5, 0.0, 1.0),
            "right_shoulder": Keypoint(0.2, 0.5, 0.0, 1.0),
            "left_elbow": Keypoint(-0.2, 0.9, 0.0, 1.0),
            "right_elbow": Keypoint(0.2, 0.2, 0.0, 1.0),
            "left_front_paw": Keypoint(-0.2, 0.9, 0.45, 1.0),
            "right_front_paw": Keypoint(0.2, -0.15, 0.0, 1.0),
            "left_hip": Keypoint(-0.16, 0.0, 0.0, 1.0),
            "right_hip": Keypoint(0.16, 0.0, 0.0, 1.0),
        }

        pose = mapper._extract_human_pose(keypoints, timestamp=0.0, prev_pose=None)

        self.assertAlmostEqual(pose.left_forward, 0.0, places=4)
        self.assertGreater(pose.left_lift, 0.3)
        self.assertAlmostEqual(pose.left_forearm_lift, 0.0, places=4)

    def test_human_direct_mapping_uses_forearm_lift_for_wingtip(self) -> None:
        mapper = ActionCommandMapper(ActionCommandMapperConfig(emit_navigation=False))
        baselines = {
            "left": {"lift": -0.55, "bend": 20.0},
            "right": {"lift": -0.55, "bend": 20.0},
            "head": {"lift": 0.25, "tilt": 0.0},
        }
        pose_a = self._make_human_pose_features(
            left_forearm_lift=0.18,
            right_forearm_lift=-0.14,
            left_bend=20.0,
            right_bend=160.0,
        )
        pose_b = self._make_human_pose_features(
            left_forearm_lift=0.18,
            right_forearm_lift=-0.14,
            left_bend=160.0,
            right_bend=20.0,
        )

        cmd_a = mapper._human_frame_to_commands_direct(timestamp=0.0, pose=pose_a, baselines=baselines)
        cmd_b = mapper._human_frame_to_commands_direct(timestamp=0.0, pose=pose_b, baselines=baselines)

        self.assertAlmostEqual(cmd_a.left_wingtip, cmd_b.left_wingtip, places=4)
        self.assertAlmostEqual(cmd_a.right_wingtip, cmd_b.right_wingtip, places=4)
        self.assertGreater(cmd_a.left_wingtip, 0.0)
        self.assertLess(cmd_a.right_wingtip, 0.0)

    def test_human_robot_motion_maps_root_mid_tip_to_forward_upper_and_forearm(self) -> None:
        mapper = ActionCommandMapper(ActionCommandMapperConfig(emit_navigation=False))
        pose = mapper._segment_to_wing_pose(
            {
                "left_h": mapper.config.hand_h_limit,
                "right_h": -mapper.config.hand_h_limit,
                "left_v": mapper.config.hand_v_min,
                "right_v": mapper.config.hand_v_max,
                "left_wingtip": mapper.config.wingtip_limit,
                "right_wingtip": -mapper.config.wingtip_limit,
            }
        )

        self.assertEqual(pose["l_root"], mapper.config.robot_wing_root_max)
        self.assertEqual(pose["r_root"], mapper.config.robot_wing_root_min)
        self.assertEqual(pose["l_mid"], mapper.config.robot_wing_mid_min)
        self.assertEqual(pose["r_mid"], mapper.config.robot_wing_mid_max)
        self.assertEqual(pose["l_tip"], mapper.config.robot_wing_tip_max)
        self.assertEqual(pose["r_tip"], mapper.config.robot_wing_tip_min)

    def test_animal_stable_alpha_decreases_when_command_traj_is_violent(self) -> None:
        mapper = ActionCommandMapper(ActionCommandMapperConfig(mapping_strategy="stable", emit_navigation=False))
        previous = CommandFrame(
            t=0.0,
            look_h=0.0,
            look_v=0.0,
            look_tilt=0.0,
            left_h=0.0,
            left_v=0.0,
            left_wingtip=0.0,
            right_h=0.0,
            right_v=0.0,
            right_wingtip=0.0,
        )
        mild = CommandFrame(
            t=0.1,
            look_h=4.0,
            look_v=2.0,
            look_tilt=3.0,
            left_h=8.0,
            left_v=5.0,
            left_wingtip=4.0,
            right_h=7.0,
            right_v=4.0,
            right_wingtip=3.0,
        )
        violent = CommandFrame(
            t=0.1,
            look_h=40.0,
            look_v=18.0,
            look_tilt=30.0,
            left_h=70.0,
            left_v=55.0,
            left_wingtip=28.0,
            right_h=68.0,
            right_v=50.0,
            right_wingtip=25.0,
        )

        mild_look_alpha, mild_hand_alpha, mild_wingtip_alpha = mapper._adaptive_animal_alphas(mild, previous)
        violent_look_alpha, violent_hand_alpha, violent_wingtip_alpha = mapper._adaptive_animal_alphas(violent, previous)

        self.assertLess(violent_look_alpha, mild_look_alpha)
        self.assertLess(violent_hand_alpha, mild_hand_alpha)
        self.assertLess(violent_wingtip_alpha, mild_wingtip_alpha)
        self.assertGreaterEqual(violent_look_alpha, mapper.config.stable_animal_look_alpha_min)
        self.assertGreaterEqual(violent_hand_alpha, mapper.config.stable_animal_hand_alpha_min)
        self.assertGreaterEqual(violent_wingtip_alpha, mapper.config.stable_animal_wingtip_alpha_min)

    def test_animal_paw_above_shoulder_gets_positive_raise_boost(self) -> None:
        mapper = ActionCommandMapper(ActionCommandMapperConfig(emit_navigation=False))
        keypoints = {
            "left_shoulder": Keypoint(0.0, 0.0, 0.0, 1.0),
            "left_elbow": Keypoint(0.1, -0.1, 0.0, 1.0),
            "left_front_paw": Keypoint(0.0, 0.2, 0.0, 1.0),
        }
        pose = PoseFeatures(
            timestamp=0.0,
            body_center=(0.0, 0.0),
            body_axis=(1.0, 0.0),
            body_angle=0.0,
            body_length=1.0,
            head_yaw=0.0,
            head_pitch=0.0,
            head_yaw_rate=0.0,
            forward_speed=0.0,
            turn_rate=0.0,
            gait_energy=0.0,
            fore_asymmetry=0.0,
            is_3d=True,
            body_center_3d=(0.0, 0.0, 0.0),
            body_axis_3d=(1.0, 0.0, 0.0),
            side_axis_3d=(0.0, 0.0, 1.0),
            up_axis_3d=(0.0, -1.0, 0.0),
            head_pitch_angle=0.0,
            head_roll=0.0,
        )
        baseline = {"lift": 0.0, "bend": 10.0}

        _, v, _ = mapper._hand_targets("left", keypoints, pose, baseline, mirrored=False)
        self.assertGreater(v, 0.0)


if __name__ == "__main__":
    unittest.main()
