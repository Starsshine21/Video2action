from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .mapper import (
    Keypoint,
    PoseFeatures,
    SoulinMapper,
    add3,
    canonicalize_keypoints,
    clamp,
    cross3,
    first_available3,
    infer_fps,
    midpoint3,
    scale3,
    sub3,
)

Point = tuple[float, float]
Point3 = tuple[float, float, float]


@dataclass(frozen=True)
class ActionCommandMapperConfig:
    mapping_strategy: str = "direct"
    emit_navigation: bool = True
    segment_duration: float = 0.2
    preserve_frame_steps: bool = False
    navigation_distance_per_body_length: float = 0.85
    navigation_max_distance: float = 4.0
    navigation_speed_gain: float = 0.18
    navigation_min_speed: float = 0.35
    navigation_max_speed: float = 1.5
    navigation_deadzone_body_lengths: float = 0.35
    look_h_limit: float = 45.0
    look_v_limit: float = 30.0
    look_tilt_limit: float = 45.0
    hand_h_limit: float = 90.0
    hand_v_min: float = -60.0
    hand_v_max: float = 80.0
    wingtip_limit: float = 40.0
    hand_horizontal_gain: float = 140.0
    hand_vertical_gain: float = 220.0
    animal_raise_above_shoulder_bonus: float = 38.0
    animal_raise_above_shoulder_gain: float = 260.0
    wingtip_gain: float = 1.2
    human_hand_v_offset: float = 28.0
    human_hand_v_gain: float = 240.0
    human_head_lift_neutral: float = 0.25
    human_forearm_lift_gain: float = 180.0
    human_forward_deadzone: float = 0.03
    human_forward_wrist_assist_gain: float = 0.35
    human_forward_lift_suppression_start: float = 0.08
    human_forward_upperarm_lift_suppression_gain: float = 3.5
    human_forward_forearm_lift_suppression_gain: float = 7.0
    human_down_arm_forward_suppression_lift: float = -0.35
    fore_asym_tilt_gain: float = 10.0
    merge_h_threshold: float = 6.0
    merge_v_threshold: float = 6.0
    merge_tilt_threshold: float = 5.0
    merge_wingtip_threshold: float = 5.0
    stable_look_alpha: float = 0.3
    stable_hand_alpha: float = 0.38
    stable_wingtip_alpha: float = 0.32
    stable_animal_adaptive_alpha: bool = True
    stable_animal_look_alpha_min: float = 0.16
    stable_animal_hand_alpha_min: float = 0.18
    stable_animal_wingtip_alpha_min: float = 0.16
    stable_animal_look_delta_ref: float = 18.0
    stable_animal_hand_delta_ref: float = 28.0
    stable_animal_wingtip_delta_ref: float = 16.0
    human_stable_look_alpha: float = 0.9
    human_stable_hand_alpha: float = 0.9
    human_stable_wingtip_alpha: float = 0.9
    stable_look_delta_limit: float = 8.0
    stable_hand_delta_limit: float = 18.0
    stable_wingtip_delta_limit: float = 12.0
    human_expressive_look_h_gain: float = 1.35
    human_look_v_deadzone: float = 0.02
    human_expressive_look_v_offset: float = 0.0
    human_expressive_look_v_deadzone: float = 0.01
    human_expressive_look_v_gain: float = 160.0
    human_expressive_look_tilt_gain: float = 1.2
    human_expressive_look_tilt_asym_gain: float = 10.0
    human_expressive_hand_h_gain: float = 175.0
    human_expressive_hand_v_offset: float = 38.0
    human_expressive_hand_v_gain: float = 280.0
    human_expressive_forearm_lift_gain: float = 220.0
    human_expressive_wingtip_gain: float = 1.6
    playful_head_yaw_gain: float = 0.55
    playful_head_gait_lift_gain: float = 18.0
    playful_head_asym_gain: float = 14.0
    playful_hand_forward_gain: float = 0.45
    playful_hand_lift_gain: float = 0.55
    playful_hand_activity_gain: float = 20.0
    playful_hand_asym_gain: float = 26.0
    playful_wingtip_activity_gain: float = 12.0
    playful_wingtip_asym_gain: float = 8.0
    robot_neck_priority: int = 50
    robot_wing_priority: int = 99
    robot_neck_y_min: float = -30.0
    robot_neck_y_max: float = 60.0
    robot_neck_z_min: float = 0.0
    robot_neck_z_max: float = 180.0
    robot_neck_z_zero: float = 90.0
    robot_neck_y_gain: float = 2.0
    robot_neck_z_gain: float = 2.0
    robot_wing_root_min: float = -11.0
    robot_wing_root_max: float = 11.0
    robot_wing_mid_min: float = -8.3
    robot_wing_mid_max: float = 16.0
    robot_wing_tip_min: float = -18.5
    robot_wing_tip_max: float = 19.0
    robot_repeat_unit_seconds: float = 0.5


@dataclass
class CommandFrame:
    t: float
    look_h: float
    look_v: float
    look_tilt: float
    left_h: float
    left_v: float
    left_wingtip: float
    right_h: float
    right_v: float
    right_wingtip: float


@dataclass
class NavigationCommand:
    x: float
    y: float
    z: float
    speed: float
    path_type: str


@dataclass
class HumanPoseFeatures:
    timestamp: float
    torso_length: float
    torso_center: Point3 | None
    forward_axis: Point3
    side_axis: Point3
    up_axis: Point3
    head_yaw: float
    head_roll: float
    head_lift: float
    left_forward: float
    right_forward: float
    left_lift: float
    right_lift: float
    left_raise: float
    right_raise: float
    left_forearm_lift: float
    right_forearm_lift: float
    left_bend: float | None
    right_bend: float | None
    arm_asymmetry: float


@dataclass
class RobotMotionStep:
    step_index: int
    timestamp: float
    neck: dict[str, float]
    pose: dict[str, float]


class ActionCommandMapper:
    def __init__(self, config: ActionCommandMapperConfig | None = None):
        self.config = config or ActionCommandMapperConfig()
        self._feature_mapper = SoulinMapper()
        if self.config.mapping_strategy not in {"direct", "stable", "playful", "expressive"}:
            raise ValueError(f"Unsupported mapping strategy: {self.config.mapping_strategy}")

    def export_sequence(self, sequence: dict[str, Any]) -> dict[str, Any]:
        if self._is_human_sequence(sequence):
            return self._export_human_sequence(sequence)

        frames = sequence.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("Input sequence must contain a non-empty frames list.")

        fps = infer_fps(sequence)
        keypoint_names = sequence.get("keypoint_names")
        schema = sequence.get("schema")

        canonical_frames: list[dict[str, Keypoint]] = []
        pose_frames: list[PoseFeatures] = []
        prev_pose: PoseFeatures | None = None
        prev_keypoints: dict[str, Keypoint] | None = None

        for index, frame in enumerate(frames):
            timestamp = float(frame.get("t", index / fps))
            keypoints = canonicalize_keypoints(
                frame.get("keypoints", frame),
                keypoint_names=keypoint_names,
                schema=schema,
            )
            pose = self._feature_mapper._extract_pose(
                keypoints,
                timestamp=timestamp,
                prev_pose=prev_pose,
                prev_keypoints=prev_keypoints,
                fps=fps,
            )
            canonical_frames.append(keypoints)
            pose_frames.append(pose)
            prev_pose = pose
            prev_keypoints = keypoints

        baselines = self._compute_baselines(canonical_frames, pose_frames)
        command_frames: list[CommandFrame] = []
        prev_command: CommandFrame | None = None
        for index, (keypoints, pose) in enumerate(zip(canonical_frames, pose_frames, strict=True)):
            timestamp = float(frames[index].get("t", index / fps))
            if self.config.mapping_strategy == "playful":
                command = self._frame_to_commands_playful(
                    timestamp=timestamp,
                    keypoints=keypoints,
                    pose=pose,
                    baselines=baselines,
                )
            else:
                command = self._frame_to_commands_direct(
                    timestamp=timestamp,
                    keypoints=keypoints,
                    pose=pose,
                    baselines=baselines,
                )
            if self.config.mapping_strategy == "stable":
                command = self._stabilize_command_frame(command, prev_command)
            command_frames.append(command)
            prev_command = command

        navigation = self._compute_navigation(pose_frames, fps=fps) if self.config.emit_navigation else NavigationCommand(
            x=0.0,
            y=0.0,
            z=0.0,
            speed=0.0,
            path_type="straight",
        )

        segments = self._segment_frames(command_frames, fps=fps)
        channel_lines = self._segments_to_lines(segments)
        channel_lines["wait"] = ""
        parser_ready = "\n".join(
            [
                self._navigation_to_text(navigation) if self.config.emit_navigation else "empty",
                channel_lines["look"] or "empty",
                channel_lines["waveleft"] or "empty",
                channel_lines["waveright"] or "empty",
                channel_lines["wait"] or "empty",
                navigation.path_type,
            ]
        ) + "\n"

        return {
            "source_name": sequence.get("name", "sequence"),
            "source_schema": sequence.get("schema", "generic"),
            "fps": round(fps, 6),
            "segment_duration": self.config.segment_duration,
            "mapping_strategy": self.config.mapping_strategy,
            "navigation_enabled": self.config.emit_navigation,
            "config": asdict(self.config),
            "navigation": asdict(navigation),
            "frames": [asdict(frame) for frame in command_frames],
            "segments": segments,
            "channels": channel_lines,
            "parser_ready_text": parser_ready,
        }

    @staticmethod
    def _is_human_sequence(sequence: dict[str, Any]) -> bool:
        schema = str(sequence.get("schema", "")).strip().lower()
        return schema in {"human_mediapipe", "human_pose", "human_pose_3d"}

    def _export_human_sequence(self, sequence: dict[str, Any]) -> dict[str, Any]:
        frames = sequence.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("Input sequence must contain a non-empty frames list.")

        fps = infer_fps(sequence)
        stream = self.begin_human_stream(
            source_name=str(sequence.get("name", "sequence")),
            source_schema=str(sequence.get("schema", "human_mediapipe")),
            fps=fps,
            keypoint_names=sequence.get("keypoint_names"),
        )
        for frame in frames:
            stream.consume_frame(frame)
        return stream.finalize()

    def begin_human_stream(
        self,
        *,
        source_name: str,
        source_schema: str,
        fps: float,
        keypoint_names: list[str] | None = None,
    ) -> "_HumanExportStream":
        return _HumanExportStream(
            mapper=self,
            source_name=source_name,
            source_schema=source_schema,
            fps=fps,
            keypoint_names=keypoint_names,
        )

    def _human_pose_to_command(self, pose: HumanPoseFeatures, previous: CommandFrame | None) -> CommandFrame:
        if self.config.mapping_strategy == "expressive":
            command = self._human_frame_to_commands_expressive(
                timestamp=pose.timestamp,
                pose=pose,
            )
        else:
            command = self._human_frame_to_commands_direct(
                timestamp=pose.timestamp,
                pose=pose,
            )
        if self.config.mapping_strategy in {"stable", "expressive"}:
            command = self._stabilize_human_command_frame(command, previous)
        return command

    def export_file(self, input_path: str | Path, output_dir: str | Path, *, loader: str = "json") -> dict[str, Any]:
        source = Path(input_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if loader != "json":
            raise ValueError(f"Unsupported loader: {loader}")

        sequence = json.loads(source.read_text(encoding="utf-8"))
        exported = self.export_sequence(sequence)
        self.write_export(exported, out_dir, prefix=source.stem)
        return exported

    def write_export(self, exported: dict[str, Any], output_dir: str | Path, *, prefix: str) -> None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{prefix}_action_commands.json"
        txt_path = out_dir / f"{prefix}_action_channels.txt"
        json_path.write_text(json.dumps(exported, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        txt_path.write_text(exported["parser_ready_text"], encoding="utf-8")
        robot_motion = exported.get("robot_motion")
        if isinstance(robot_motion, dict):
            robot_json_path = out_dir / f"{prefix}_robot_commands.json"
            robot_json_path.write_text(json.dumps(robot_motion, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    def _compute_baselines(
        self,
        canonical_frames: list[dict[str, Keypoint]],
        pose_frames: list[PoseFeatures],
    ) -> dict[str, dict[str, float]]:
        baselines: dict[str, dict[str, float]] = {
            "left": {"lift": 0.6, "bend": 25.0},
            "right": {"lift": 0.6, "bend": 25.0},
            "head": {"lift": 0.0, "tilt": 0.0},
        }
        for side in ["left", "right"]:
            lifts: list[float] = []
            bends: list[float] = []
            for keypoints, pose in zip(canonical_frames, pose_frames, strict=True):
                shoulder = self._point3(keypoints, f"{side}_shoulder")
                elbow = self._point3(keypoints, f"{side}_elbow")
                paw = self._point3(keypoints, f"{side}_front_paw")
                if shoulder and paw:
                    lifts.append(self._limb_drop_measure(shoulder, paw, pose))
                bend = self._elbow_bend_deg(shoulder, elbow, paw)
                if bend is not None:
                    bends.append(bend)
            if lifts:
                baselines[side]["lift"] = statistics.median(lifts)
            if bends:
                baselines[side]["bend"] = statistics.median(bends)

        head_lifts: list[float] = []
        head_tilts: list[float] = []
        for keypoints, pose in zip(canonical_frames, pose_frames, strict=True):
            neck = self._point3(keypoints, "neck")
            nose = self._point3(keypoints, "nose")
            if neck and nose:
                head_lifts.append(self._head_lift_measure(neck, nose, pose))
            head_tilts.append(self._head_tilt_proxy_deg(keypoints, pose))
        if head_lifts:
            baselines["head"]["lift"] = statistics.median(head_lifts)
        if head_tilts:
            baselines["head"]["tilt"] = statistics.median(head_tilts)
        return baselines

    def _compute_navigation(self, pose_frames: list[PoseFeatures], *, fps: float) -> NavigationCommand:
        valid_lengths = [pose.body_length for pose in pose_frames if pose.body_length > 1e-6]
        body_length = statistics.median(valid_lengths) if valid_lengths else 1.0

        forward_body_lengths = 0.0
        lateral_body_lengths = 0.0
        net_body_lengths = 0.0
        window_size = max(3, min(10, max(len(pose_frames) // 5, 3)))

        start_window_3d = [
            pose for pose in pose_frames[:window_size]
            if (
                pose.is_3d
                and pose.body_center_3d is not None
                and pose.body_axis_3d is not None
                and pose.side_axis_3d is not None
                and pose.up_axis_3d is not None
            )
        ]
        end_window_3d = [
            pose for pose in pose_frames[-window_size:]
            if pose.is_3d and pose.body_center_3d is not None
        ]

        if start_window_3d and end_window_3d:
            start_center = self._median_point3([pose.body_center_3d for pose in start_window_3d if pose.body_center_3d is not None])
            end_center = self._median_point3([pose.body_center_3d for pose in end_window_3d if pose.body_center_3d is not None])
            up_axis = self._average_axis3([pose.up_axis_3d for pose in start_window_3d if pose.up_axis_3d is not None], fallback=start_window_3d[0].up_axis_3d)
            forward_seed = self._average_axis3([pose.body_axis_3d for pose in start_window_3d if pose.body_axis_3d is not None], fallback=start_window_3d[0].body_axis_3d)
            forward_axis = self._project_to_plane3(forward_seed, up_axis)
            side_axis = self._average_axis3([pose.side_axis_3d for pose in start_window_3d if pose.side_axis_3d is not None], fallback=start_window_3d[0].side_axis_3d)

            if self._norm3(forward_axis) < 1e-6:
                forward_axis = forward_seed
            side_axis = self._project_to_plane3(side_axis, up_axis)
            if self._norm3(side_axis) < 1e-6:
                side_axis = (
                    up_axis[1] * forward_axis[2] - up_axis[2] * forward_axis[1],
                    up_axis[2] * forward_axis[0] - up_axis[0] * forward_axis[2],
                    up_axis[0] * forward_axis[1] - up_axis[1] * forward_axis[0],
                )

            forward_axis = self._unit3(forward_axis, fallback=(1.0, 0.0, 0.0))
            side_axis = self._unit3(side_axis, fallback=(0.0, 1.0, 0.0))

            delta3 = (
                end_center[0] - start_center[0],
                end_center[1] - start_center[1],
                end_center[2] - start_center[2],
            )
            delta3 = self._project_to_plane3(delta3, up_axis)
            forward_body_lengths = self._dot3(delta3, forward_axis) / max(body_length, 1e-6)
            lateral_body_lengths = self._dot3(delta3, side_axis) / max(body_length, 1e-6)
        else:
            start_window_2d = [pose for pose in pose_frames[:window_size] if pose.body_center is not None]
            end_window_2d = [pose for pose in pose_frames[-window_size:] if pose.body_center is not None]
            if start_window_2d and end_window_2d:
                start_center_2d = self._median_point([pose.body_center for pose in start_window_2d if pose.body_center is not None])
                end_center_2d = self._median_point([pose.body_center for pose in end_window_2d if pose.body_center is not None])
                forward_axis_2d = self._average_axis2([pose.body_axis for pose in start_window_2d], fallback=start_window_2d[0].body_axis)
                side_axis_2d = (-forward_axis_2d[1], forward_axis_2d[0])
                delta2 = (
                    end_center_2d[0] - start_center_2d[0],
                    end_center_2d[1] - start_center_2d[1],
                )
                forward_body_lengths = (
                    delta2[0] * forward_axis_2d[0] + delta2[1] * forward_axis_2d[1]
                ) / max(body_length, 1e-6)
                lateral_body_lengths = (
                    delta2[0] * side_axis_2d[0] + delta2[1] * side_axis_2d[1]
                ) / max(body_length, 1e-6)

        net_body_lengths = math.hypot(forward_body_lengths, lateral_body_lengths)

        if net_body_lengths < self.config.navigation_deadzone_body_lengths:
            target_x = 0.0
            target_z = 0.0
        else:
            target_x = clamp(
                lateral_body_lengths * self.config.navigation_distance_per_body_length,
                -self.config.navigation_max_distance,
                self.config.navigation_max_distance,
            )
            target_z = clamp(
                forward_body_lengths * self.config.navigation_distance_per_body_length,
                -self.config.navigation_max_distance,
                self.config.navigation_max_distance,
            )

        speed = clamp(
            self.config.navigation_min_speed + net_body_lengths * self.config.navigation_speed_gain,
            self.config.navigation_min_speed,
            self.config.navigation_max_speed,
        )

        return NavigationCommand(
            x=round(target_x, 3),
            y=0.0,
            z=round(target_z, 3),
            speed=round(speed, 3),
            path_type="straight",
        )

    def _extract_human_pose(
        self,
        keypoints: dict[str, Keypoint],
        *,
        timestamp: float,
        prev_pose: HumanPoseFeatures | None,
        world_keypoints: dict[str, Keypoint] | None = None,
    ) -> HumanPoseFeatures:
        world_points = world_keypoints or keypoints
        left_shoulder_2d = self._point(keypoints, "left_shoulder")
        right_shoulder_2d = self._point(keypoints, "right_shoulder")
        left_elbow_2d = self._point(keypoints, "left_elbow")
        right_elbow_2d = self._point(keypoints, "right_elbow")
        left_wrist_2d = self._point(keypoints, "left_front_paw")
        right_wrist_2d = self._point(keypoints, "right_front_paw")

        left_shoulder_3d = self._point3(world_points, "left_shoulder")
        right_shoulder_3d = self._point3(world_points, "right_shoulder")
        left_elbow_3d = self._point3(world_points, "left_elbow")
        right_elbow_3d = self._point3(world_points, "right_elbow")
        left_wrist_3d = self._point3(world_points, "left_front_paw")
        right_wrist_3d = self._point3(world_points, "right_front_paw")

        shoulder_center_2d = (
            ((left_shoulder_2d[0] + right_shoulder_2d[0]) * 0.5, (left_shoulder_2d[1] + right_shoulder_2d[1]) * 0.5)
            if left_shoulder_2d and right_shoulder_2d
            else first_available3(
                (left_shoulder_2d[0], left_shoulder_2d[1], 0.0) if left_shoulder_2d else None,
                (right_shoulder_2d[0], right_shoulder_2d[1], 0.0) if right_shoulder_2d else None,
            )
        )
        shoulder_center_3d = midpoint3(left_shoulder_3d, right_shoulder_3d) if left_shoulder_3d and right_shoulder_3d else first_available3(
            left_shoulder_3d,
            right_shoulder_3d,
        )

        shoulder_span_2d = self._point_distance_2d(left_shoulder_2d, right_shoulder_2d)
        if shoulder_span_2d is None or shoulder_span_2d < 1e-3:
            shoulder_span_2d = prev_pose.torso_length if prev_pose else 0.18
        torso_length = max(shoulder_span_2d, 1e-3)

        shoulder_span_3d = self._point_distance_3d(left_shoulder_3d, right_shoulder_3d)
        if shoulder_span_3d is None or shoulder_span_3d < 1e-3:
            shoulder_span_3d = max(torso_length, 1e-3)

        head_yaw = self._human_head_yaw_from_face_2d(
            keypoints,
            default=(prev_pose.head_yaw if prev_pose else 0.0),
        )
        head_roll = self._human_head_roll_from_face_2d(
            keypoints,
            default=(prev_pose.head_roll if prev_pose else 0.0),
        )

        left_lift = self._human_lift_measure_2d(
            left_shoulder_2d,
            left_elbow_2d,
            scale=torso_length,
            default=(prev_pose.left_lift if prev_pose else 0.0),
        )
        right_lift = self._human_lift_measure_2d(
            right_shoulder_2d,
            right_elbow_2d,
            scale=torso_length,
            default=(prev_pose.right_lift if prev_pose else 0.0),
        )
        left_forearm_lift = self._human_lift_measure_2d(
            left_elbow_2d,
            left_wrist_2d,
            scale=torso_length,
            default=(prev_pose.left_forearm_lift if prev_pose else 0.0),
        )
        right_forearm_lift = self._human_lift_measure_2d(
            right_elbow_2d,
            right_wrist_2d,
            scale=torso_length,
            default=(prev_pose.right_forearm_lift if prev_pose else 0.0),
        )

        left_forward = self._human_forward_measure_3d(
            left_shoulder_3d,
            left_elbow_3d,
            left_wrist_3d,
            scale=shoulder_span_3d,
            default=(prev_pose.left_forward if prev_pose else 0.0),
        )
        right_forward = self._human_forward_measure_3d(
            right_shoulder_3d,
            right_elbow_3d,
            right_wrist_3d,
            scale=shoulder_span_3d,
            default=(prev_pose.right_forward if prev_pose else 0.0),
        )

        left_raise = left_lift
        right_raise = right_lift
        left_bend = self._elbow_bend_deg(left_shoulder_2d, left_elbow_2d, left_wrist_2d)
        right_bend = self._elbow_bend_deg(right_shoulder_2d, right_elbow_2d, right_wrist_2d)
        arm_asymmetry = clamp(left_lift - right_lift, -1.0, 1.0)

        return HumanPoseFeatures(
            timestamp=timestamp,
            torso_length=torso_length,
            torso_center=shoulder_center_3d,
            forward_axis=(0.0, 0.0, 1.0),
            side_axis=(1.0, 0.0, 0.0),
            up_axis=(0.0, -1.0, 0.0),
            head_yaw=head_yaw,
            head_roll=head_roll,
            head_lift=self.config.human_head_lift_neutral,
            left_forward=left_forward,
            right_forward=right_forward,
            left_lift=left_lift,
            right_lift=right_lift,
            left_raise=left_raise,
            right_raise=right_raise,
            left_forearm_lift=left_forearm_lift,
            right_forearm_lift=right_forearm_lift,
            left_bend=left_bend,
            right_bend=right_bend,
            arm_asymmetry=arm_asymmetry,
        )

    @staticmethod
    def _point_distance_2d(first: Point | None, second: Point | None) -> float | None:
        if not first or not second:
            return None
        return math.hypot(second[0] - first[0], second[1] - first[1])

    @staticmethod
    def _point_distance_3d(first: Point3 | None, second: Point3 | None) -> float | None:
        if not first or not second:
            return None
        return math.sqrt(
            (second[0] - first[0]) * (second[0] - first[0])
            + (second[1] - first[1]) * (second[1] - first[1])
            + (second[2] - first[2]) * (second[2] - first[2])
        )

    @staticmethod
    def _human_lift_measure_2d(
        start: Point | None,
        end: Point | None,
        *,
        scale: float,
        default: float,
    ) -> float:
        if not start or not end:
            return default
        return (start[1] - end[1]) / max(scale, 1e-6)

    def _human_forward_measure_3d(
        self,
        shoulder: Point3 | None,
        elbow: Point3 | None,
        wrist: Point3 | None,
        *,
        scale: float,
        default: float,
    ) -> float:
        if shoulder is None:
            return default
        scale = max(scale, 1e-6)
        elbow_raw = None if elbow is None else (shoulder[2] - elbow[2]) / scale
        wrist_raw = None if wrist is None else (shoulder[2] - wrist[2]) / scale
        if elbow_raw is None and wrist_raw is None:
            return default

        if elbow_raw is None:
            raw = wrist_raw
        elif wrist_raw is None:
            raw = elbow_raw
        else:
            wrist_bonus = max(0.0, wrist_raw - elbow_raw)
            raw = elbow_raw + self.config.human_forward_wrist_assist_gain * wrist_bonus

        deadzone = self.config.human_forward_deadzone
        if abs(raw) <= deadzone:
            return 0.0
        adjusted = math.copysign(abs(raw) - deadzone, raw)
        return clamp(adjusted, -1.0, 1.0)

    def _human_head_yaw_from_face_2d(
        self,
        keypoints: dict[str, Keypoint],
        *,
        default: float,
    ) -> float:
        nose = self._point(keypoints, "nose")
        left_eye = self._point(keypoints, "left_eye")
        right_eye = self._point(keypoints, "right_eye")
        if not nose or not left_eye or not right_eye:
            return default
        eye_center = ((left_eye[0] + right_eye[0]) * 0.5, (left_eye[1] + right_eye[1]) * 0.5)
        eye_span = abs(left_eye[0] - right_eye[0])
        if eye_span < 1e-6:
            return default
        normalized_offset = clamp((nose[0] - eye_center[0]) / eye_span, -1.0, 1.0)
        return normalized_offset * 0.35

    def _human_head_roll_from_face_2d(
        self,
        keypoints: dict[str, Keypoint],
        *,
        default: float,
    ) -> float:
        left_eye = self._point(keypoints, "left_eye")
        right_eye = self._point(keypoints, "right_eye")
        left_shoulder = self._point(keypoints, "left_shoulder")
        right_shoulder = self._point(keypoints, "right_shoulder")
        if not left_eye or not right_eye:
            return default
        eye_angle = math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
        if left_shoulder and right_shoulder:
            shoulder_angle = math.atan2(right_shoulder[1] - left_shoulder[1], right_shoulder[0] - left_shoulder[0])
        else:
            shoulder_angle = 0.0
        return clamp(eye_angle - shoulder_angle, -0.5, 0.5)

    def _human_frame_to_commands_direct(
        self,
        *,
        timestamp: float,
        pose: HumanPoseFeatures,
    ) -> CommandFrame:
        return self._human_frame_to_commands_simple(
            timestamp=timestamp,
            pose=pose,
            look_h_gain=1.0,
            hand_h_gain=self.config.hand_horizontal_gain,
            upperarm_lift_gain=self.config.human_hand_v_gain,
            forearm_lift_gain=self.config.human_forearm_lift_gain,
            look_tilt_gain=1.0,
        )

    def _human_frame_to_commands_expressive(
        self,
        *,
        timestamp: float,
        pose: HumanPoseFeatures,
    ) -> CommandFrame:
        return self._human_frame_to_commands_simple(
            timestamp=timestamp,
            pose=pose,
            look_h_gain=self.config.human_expressive_look_h_gain,
            hand_h_gain=self.config.human_expressive_hand_h_gain,
            upperarm_lift_gain=self.config.human_expressive_hand_v_gain,
            forearm_lift_gain=self.config.human_expressive_forearm_lift_gain,
            look_tilt_gain=self.config.human_expressive_look_tilt_gain,
        )

    def _human_frame_to_commands_simple(
        self,
        *,
        timestamp: float,
        pose: HumanPoseFeatures,
        look_h_gain: float,
        hand_h_gain: float,
        upperarm_lift_gain: float,
        forearm_lift_gain: float,
        look_tilt_gain: float,
    ) -> CommandFrame:
        look_h = clamp(
            math.degrees(pose.head_yaw) * look_h_gain,
            -self.config.look_h_limit,
            self.config.look_h_limit,
        )
        look_v = 0.0
        look_tilt = 0.0
        right_forward = self._suppress_down_arm_forward(
            pose.right_forward,
            upper_lift=pose.right_lift,
            forearm_lift=pose.right_forearm_lift,
        )
        left_forward = self._suppress_down_arm_forward(
            pose.left_forward,
            upper_lift=pose.left_lift,
            forearm_lift=pose.left_forearm_lift,
        )
        mirrored_left_h = clamp(
            hand_h_gain * right_forward,
            -self.config.hand_h_limit,
            self.config.hand_h_limit,
        )
        mirrored_right_h = clamp(
            hand_h_gain * left_forward,
            -self.config.hand_h_limit,
            self.config.hand_h_limit,
        )
        right_lift = self._suppress_forward_projected_lift(
            pose.right_lift,
            right_forward,
            gain=self.config.human_forward_upperarm_lift_suppression_gain,
        )
        left_lift = self._suppress_forward_projected_lift(
            pose.left_lift,
            left_forward,
            gain=self.config.human_forward_upperarm_lift_suppression_gain,
        )
        right_forearm_lift = self._suppress_forward_projected_lift(
            pose.right_forearm_lift,
            right_forward,
            gain=self.config.human_forward_forearm_lift_suppression_gain,
        )
        left_forearm_lift = self._suppress_forward_projected_lift(
            pose.left_forearm_lift,
            left_forward,
            gain=self.config.human_forward_forearm_lift_suppression_gain,
        )
        mirrored_left_v = clamp(
            upperarm_lift_gain * right_lift,
            self.config.hand_v_min,
            self.config.hand_v_max,
        )
        mirrored_right_v = clamp(
            upperarm_lift_gain * left_lift,
            self.config.hand_v_min,
            self.config.hand_v_max,
        )
        mirrored_left_wingtip = clamp(
            forearm_lift_gain * right_forearm_lift,
            -self.config.wingtip_limit,
            self.config.wingtip_limit,
        )
        mirrored_right_wingtip = clamp(
            forearm_lift_gain * left_forearm_lift,
            -self.config.wingtip_limit,
            self.config.wingtip_limit,
        )
        return CommandFrame(
            t=round(timestamp, 6),
            look_h=round(look_h, 4),
            look_v=round(look_v, 4),
            look_tilt=round(look_tilt, 4),
            left_h=round(mirrored_left_h, 4),
            left_v=round(mirrored_left_v, 4),
            left_wingtip=round(mirrored_left_wingtip, 4),
            right_h=round(mirrored_right_h, 4),
            right_v=round(mirrored_right_v, 4),
            right_wingtip=round(mirrored_right_wingtip, 4),
        )

    def _suppress_forward_projected_lift(self, lift: float, forward: float, *, gain: float) -> float:
        if lift <= 0.0:
            return lift
        over_forward = max(0.0, forward - self.config.human_forward_lift_suppression_start)
        if over_forward <= 0.0:
            return lift
        return max(0.0, lift - over_forward * gain)

    def _suppress_down_arm_forward(self, forward: float, *, upper_lift: float, forearm_lift: float) -> float:
        if forward <= 0.0:
            return forward
        threshold = self.config.human_down_arm_forward_suppression_lift
        if upper_lift <= threshold and forearm_lift <= threshold:
            return 0.0
        return forward

    def _frame_to_commands_direct(
        self,
        *,
        timestamp: float,
        keypoints: dict[str, Keypoint],
        pose: PoseFeatures,
        baselines: dict[str, dict[str, float]],
    ) -> CommandFrame:
        look_h = clamp(math.degrees(pose.head_yaw), -self.config.look_h_limit, self.config.look_h_limit)
        look_v = clamp(
            self._head_vertical_deg(keypoints, pose, baselines["head"]),
            0.0,
            self.config.look_v_limit,
        )
        look_tilt = clamp(
            self._head_tilt_proxy_deg(keypoints, pose) - baselines["head"]["tilt"] + pose.fore_asymmetry * self.config.fore_asym_tilt_gain,
            -self.config.look_tilt_limit,
            self.config.look_tilt_limit,
        )

        left_h, left_v, left_wingtip = self._hand_targets("left", keypoints, pose, baselines["left"], mirrored=False)
        right_h, right_v, right_wingtip = self._hand_targets("right", keypoints, pose, baselines["right"], mirrored=True)

        return CommandFrame(
            t=round(timestamp, 6),
            look_h=round(look_h, 4),
            look_v=round(look_v, 4),
            look_tilt=round(look_tilt, 4),
            left_h=round(left_h, 4),
            left_v=round(left_v, 4),
            left_wingtip=round(left_wingtip, 4),
            right_h=round(right_h, 4),
            right_v=round(right_v, 4),
            right_wingtip=round(right_wingtip, 4),
        )

    def _stabilize_command_frame(self, current: CommandFrame, previous: CommandFrame | None) -> CommandFrame:
        if previous is None:
            return current

        look_alpha, hand_alpha, wingtip_alpha = self._adaptive_animal_alphas(current, previous)

        look_h = self._stabilize_scalar(
            previous.look_h,
            current.look_h * 0.72,
            alpha=look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )
        look_v = self._stabilize_scalar(
            previous.look_v,
            current.look_v,
            alpha=look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )
        look_tilt = self._stabilize_scalar(
            previous.look_tilt,
            current.look_tilt * 0.75,
            alpha=look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )

        left_h = self._stabilize_scalar(
            previous.left_h,
            current.left_h * 0.85,
            alpha=hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        left_v = self._stabilize_scalar(
            previous.left_v,
            current.left_v * 0.9,
            alpha=hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        left_wingtip = self._stabilize_scalar(
            previous.left_wingtip,
            current.left_wingtip * 0.8,
            alpha=wingtip_alpha,
            delta_limit=self.config.stable_wingtip_delta_limit,
        )

        right_h = self._stabilize_scalar(
            previous.right_h,
            current.right_h * 0.85,
            alpha=hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        right_v = self._stabilize_scalar(
            previous.right_v,
            current.right_v * 0.9,
            alpha=hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        right_wingtip = self._stabilize_scalar(
            previous.right_wingtip,
            current.right_wingtip * 0.8,
            alpha=wingtip_alpha,
            delta_limit=self.config.stable_wingtip_delta_limit,
        )

        return CommandFrame(
            t=current.t,
            look_h=round(look_h, 4),
            look_v=round(look_v, 4),
            look_tilt=round(look_tilt, 4),
            left_h=round(left_h, 4),
            left_v=round(left_v, 4),
            left_wingtip=round(left_wingtip, 4),
            right_h=round(right_h, 4),
            right_v=round(right_v, 4),
            right_wingtip=round(right_wingtip, 4),
        )

    def _adaptive_animal_alphas(self, current: CommandFrame, previous: CommandFrame) -> tuple[float, float, float]:
        if not self.config.stable_animal_adaptive_alpha:
            return (
                self.config.stable_look_alpha,
                self.config.stable_hand_alpha,
                self.config.stable_wingtip_alpha,
            )

        look_targets = (
            current.look_h * 0.72,
            current.look_v,
            current.look_tilt * 0.75,
        )
        look_previous = (
            previous.look_h,
            previous.look_v,
            previous.look_tilt,
        )
        look_intensity = max(
            abs(target - prev) for target, prev in zip(look_targets, look_previous, strict=True)
        ) / max(self.config.stable_animal_look_delta_ref, 1e-6)

        hand_targets = (
            current.left_h * 0.85,
            current.left_v * 0.9,
            current.right_h * 0.85,
            current.right_v * 0.9,
        )
        hand_previous = (
            previous.left_h,
            previous.left_v,
            previous.right_h,
            previous.right_v,
        )
        hand_intensity = max(
            abs(target - prev) for target, prev in zip(hand_targets, hand_previous, strict=True)
        ) / max(self.config.stable_animal_hand_delta_ref, 1e-6)

        wingtip_targets = (
            current.left_wingtip * 0.8,
            current.right_wingtip * 0.8,
        )
        wingtip_previous = (
            previous.left_wingtip,
            previous.right_wingtip,
        )
        wingtip_intensity = max(
            abs(target - prev) for target, prev in zip(wingtip_targets, wingtip_previous, strict=True)
        ) / max(self.config.stable_animal_wingtip_delta_ref, 1e-6)

        return (
            self._adaptive_alpha(
                self.config.stable_look_alpha,
                self.config.stable_animal_look_alpha_min,
                look_intensity,
            ),
            self._adaptive_alpha(
                self.config.stable_hand_alpha,
                self.config.stable_animal_hand_alpha_min,
                hand_intensity,
            ),
            self._adaptive_alpha(
                self.config.stable_wingtip_alpha,
                self.config.stable_animal_wingtip_alpha_min,
                wingtip_intensity,
            ),
        )

    @staticmethod
    def _adaptive_alpha(base_alpha: float, min_alpha: float, intensity: float) -> float:
        clamped = clamp(intensity, 0.0, 1.0)
        return min_alpha + (base_alpha - min_alpha) * (1.0 - clamped)

    def _stabilize_human_command_frame(self, current: CommandFrame, previous: CommandFrame | None) -> CommandFrame:
        if previous is None:
            return current

        look_h = self._stabilize_scalar(
            previous.look_h,
            current.look_h,
            alpha=self.config.human_stable_look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )
        look_v = self._stabilize_scalar(
            previous.look_v,
            current.look_v,
            alpha=self.config.human_stable_look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )
        look_tilt = self._stabilize_scalar(
            previous.look_tilt,
            current.look_tilt,
            alpha=self.config.human_stable_look_alpha,
            delta_limit=self.config.stable_look_delta_limit,
        )

        left_h = self._stabilize_scalar(
            previous.left_h,
            current.left_h,
            alpha=self.config.human_stable_hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        left_v = self._stabilize_scalar(
            previous.left_v,
            current.left_v,
            alpha=self.config.human_stable_hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        left_wingtip = self._stabilize_scalar(
            previous.left_wingtip,
            current.left_wingtip,
            alpha=self.config.human_stable_wingtip_alpha,
            delta_limit=self.config.stable_wingtip_delta_limit,
        )

        right_h = self._stabilize_scalar(
            previous.right_h,
            current.right_h,
            alpha=self.config.human_stable_hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        right_v = self._stabilize_scalar(
            previous.right_v,
            current.right_v,
            alpha=self.config.human_stable_hand_alpha,
            delta_limit=self.config.stable_hand_delta_limit,
        )
        right_wingtip = self._stabilize_scalar(
            previous.right_wingtip,
            current.right_wingtip,
            alpha=self.config.human_stable_wingtip_alpha,
            delta_limit=self.config.stable_wingtip_delta_limit,
        )

        return CommandFrame(
            t=current.t,
            look_h=round(look_h, 4),
            look_v=round(look_v, 4),
            look_tilt=round(look_tilt, 4),
            left_h=round(left_h, 4),
            left_v=round(left_v, 4),
            left_wingtip=round(left_wingtip, 4),
            right_h=round(right_h, 4),
            right_v=round(right_v, 4),
            right_wingtip=round(right_wingtip, 4),
        )

    def _frame_to_commands_playful(
        self,
        *,
        timestamp: float,
        keypoints: dict[str, Keypoint],
        pose: PoseFeatures,
        baselines: dict[str, dict[str, float]],
    ) -> CommandFrame:
        direct = self._frame_to_commands_direct(
            timestamp=timestamp,
            keypoints=keypoints,
            pose=pose,
            baselines=baselines,
        )
        activity = clamp(pose.gait_energy * self.config.playful_hand_activity_gain, 0.0, 24.0)
        fore_bias = clamp(pose.fore_asymmetry * self.config.playful_hand_asym_gain, -24.0, 24.0)
        head_bias = pose.fore_asymmetry * self.config.playful_head_asym_gain
        lift_bias = pose.gait_energy * self.config.playful_head_gait_lift_gain

        look_h = clamp(
            direct.look_h * self.config.playful_head_yaw_gain + head_bias,
            -self.config.look_h_limit,
            self.config.look_h_limit,
        )
        look_v = clamp(
            6.0 + direct.look_v * 0.55 + lift_bias,
            0.0,
            self.config.look_v_limit,
        )
        look_tilt = clamp(
            direct.look_tilt * 0.5 + head_bias,
            -self.config.look_tilt_limit,
            self.config.look_tilt_limit,
        )

        left_h = clamp(
            direct.left_h * self.config.playful_hand_forward_gain + fore_bias,
            -self.config.hand_h_limit,
            self.config.hand_h_limit,
        )
        right_h = clamp(
            direct.right_h * self.config.playful_hand_forward_gain - fore_bias,
            -self.config.hand_h_limit,
            self.config.hand_h_limit,
        )

        left_v = clamp(
            max(direct.left_v, 0.0) * self.config.playful_hand_lift_gain + activity + max(fore_bias * 0.35, 0.0),
            self.config.hand_v_min,
            self.config.hand_v_max,
        )
        right_v = clamp(
            max(direct.right_v, 0.0) * self.config.playful_hand_lift_gain + activity + max(-fore_bias * 0.35, 0.0),
            self.config.hand_v_min,
            self.config.hand_v_max,
        )

        left_wingtip = clamp(
            direct.left_wingtip * 0.45
            + pose.gait_energy * self.config.playful_wingtip_activity_gain
            + pose.fore_asymmetry * self.config.playful_wingtip_asym_gain,
            -self.config.wingtip_limit,
            self.config.wingtip_limit,
        )
        right_wingtip = clamp(
            direct.right_wingtip * 0.45
            + pose.gait_energy * self.config.playful_wingtip_activity_gain
            - pose.fore_asymmetry * self.config.playful_wingtip_asym_gain,
            -self.config.wingtip_limit,
            self.config.wingtip_limit,
        )

        return CommandFrame(
            t=round(timestamp, 6),
            look_h=round(look_h, 4),
            look_v=round(look_v, 4),
            look_tilt=round(look_tilt, 4),
            left_h=round(left_h, 4),
            left_v=round(left_v, 4),
            left_wingtip=round(left_wingtip, 4),
            right_h=round(right_h, 4),
            right_v=round(right_v, 4),
            right_wingtip=round(right_wingtip, 4),
        )

    def _hand_targets(
        self,
        side: str,
        keypoints: dict[str, Keypoint],
        pose: PoseFeatures,
        baseline: dict[str, float],
        *,
        mirrored: bool,
    ) -> tuple[float, float, float]:
        shoulder_2d = self._point(keypoints, f"{side}_shoulder")
        elbow_3d = self._point3(keypoints, f"{side}_elbow")
        shoulder_3d = self._point3(keypoints, f"{side}_shoulder")
        paw_2d = self._point(keypoints, f"{side}_front_paw")
        paw_3d = self._point3(keypoints, f"{side}_front_paw")
        if not shoulder_2d or not paw_2d or not shoulder_3d or not paw_3d:
            return 0.0, 0.0, 0.0

        rel = (paw_2d[0] - shoulder_2d[0], paw_2d[1] - shoulder_2d[1])
        rel3 = (paw_3d[0] - shoulder_3d[0], paw_3d[1] - shoulder_3d[1], paw_3d[2] - shoulder_3d[2])
        along_body = self._forward_measure(rel, rel3, pose)
        h = clamp(along_body * self.config.hand_horizontal_gain, -self.config.hand_h_limit, self.config.hand_h_limit)

        lift_value = self._limb_drop_measure(shoulder_3d, paw_3d, pose)
        v = (baseline["lift"] - lift_value) * self.config.hand_vertical_gain

        # For dogs, a paw crossing shoulder height is already a clear "raise paw"
        # cue. Keep the baseline-relative term, but once the paw is above the
        # shoulder in world vertical coordinates, promote it to a stronger positive
        # wing raise so seated paw-raise clips do not stay negative.
        if pose.is_3d:
            raise_over_shoulder = max(0.0, (paw_3d[1] - shoulder_3d[1]) / max(pose.body_length, 1e-6))
            if raise_over_shoulder > 0.0:
                shoulder_raise_v = (
                    self.config.animal_raise_above_shoulder_bonus
                    + raise_over_shoulder * self.config.animal_raise_above_shoulder_gain
                )
                v = max(v, shoulder_raise_v)

        v = clamp(v, self.config.hand_v_min, self.config.hand_v_max)

        bend = self._elbow_bend_deg(shoulder_3d, elbow_3d, paw_3d)
        if bend is None:
            bend = baseline["bend"]
        wingtip_mag = clamp(
            (bend - baseline["bend"]) * self.config.wingtip_gain,
            -self.config.wingtip_limit,
            self.config.wingtip_limit,
        )
        wingtip = -wingtip_mag if mirrored else wingtip_mag
        return h, v, wingtip

    def _segment_frames(self, command_frames: list[CommandFrame], *, fps: float) -> dict[str, list[dict[str, Any]]]:
        segment_size = 1 if self.config.preserve_frame_steps else max(1, round(self.config.segment_duration * fps))
        raw_segments = {
            "look": [],
            "waveleft": [],
            "waveright": [],
        }

        for start in range(0, len(command_frames), segment_size):
            chunk = command_frames[start : start + segment_size]
            duration = len(chunk) / fps
            raw_segments["look"].append(
                {
                    "command": "look",
                    "h": self._avg(chunk, "look_h"),
                    "v": self._avg(chunk, "look_v"),
                    "tilt": self._avg(chunk, "look_tilt"),
                    "duration": duration,
                }
            )
            raw_segments["waveleft"].append(
                {
                    "command": "waveleft",
                    "h": self._avg(chunk, "left_h"),
                    "v": self._avg(chunk, "left_v"),
                    "wingtip": self._avg(chunk, "left_wingtip"),
                    "duration": duration,
                }
            )
            raw_segments["waveright"].append(
                {
                    "command": "waveright",
                    "h": self._avg(chunk, "right_h"),
                    "v": self._avg(chunk, "right_v"),
                    "wingtip": self._avg(chunk, "right_wingtip"),
                    "duration": duration,
                }
            )

        if self.config.preserve_frame_steps:
            return {
                channel: [{**item, "text": self._segment_to_text(item)} for item in items]
                for channel, items in raw_segments.items()
            }
        return {channel: self._merge_segments(items) for channel, items in raw_segments.items()}

    def _segment_frames_unified(self, command_frames: list[CommandFrame], *, fps: float) -> list[dict[str, Any]]:
        segment_size = 1 if self.config.preserve_frame_steps else max(1, round(self.config.segment_duration * fps))
        raw_segments: list[dict[str, Any]] = []
        for start in range(0, len(command_frames), segment_size):
            chunk = command_frames[start : start + segment_size]
            duration = len(chunk) / fps
            raw_segments.append(
                {
                    "look_h": self._avg(chunk, "look_h"),
                    "look_v": self._avg(chunk, "look_v"),
                    "look_tilt": self._avg(chunk, "look_tilt"),
                    "left_h": self._avg(chunk, "left_h"),
                    "left_v": self._avg(chunk, "left_v"),
                    "left_wingtip": self._avg(chunk, "left_wingtip"),
                    "right_h": self._avg(chunk, "right_h"),
                    "right_v": self._avg(chunk, "right_v"),
                    "right_wingtip": self._avg(chunk, "right_wingtip"),
                    "duration": duration,
                }
            )
        if self.config.preserve_frame_steps:
            return [{**item, "repeat_count": 1} for item in raw_segments]
        return self._merge_unified_segments(raw_segments)

    def _command_frame_to_unified_segment(self, command: CommandFrame, *, fps: float) -> dict[str, Any]:
        return {
            "look_h": command.look_h,
            "look_v": command.look_v,
            "look_tilt": command.look_tilt,
            "left_h": command.left_h,
            "left_v": command.left_v,
            "left_wingtip": command.left_wingtip,
            "right_h": command.right_h,
            "right_v": command.right_v,
            "right_wingtip": command.right_wingtip,
            "duration": 1.0 / max(fps, 1e-6),
            "repeat_count": 1,
        }

    def _merge_unified_segments(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        merged: list[dict[str, Any]] = [items[0].copy()]
        for current in items[1:]:
            last = merged[-1]
            if self._unified_segments_close(last, current):
                total_duration = last["duration"] + current["duration"]
                weight_last = last["duration"] / total_duration
                weight_current = current["duration"] / total_duration
                for key in [
                    "look_h",
                    "look_v",
                    "look_tilt",
                    "left_h",
                    "left_v",
                    "left_wingtip",
                    "right_h",
                    "right_v",
                    "right_wingtip",
                ]:
                    last[key] = round(last[key] * weight_last + current[key] * weight_current, 3)
                last["duration"] = round(total_duration, 3)
            else:
                merged.append(current.copy())
        for item in merged:
            item["repeat_count"] = self._segment_repeat_count(item["duration"])
        return merged

    def _unified_segments_close(self, first: dict[str, Any], second: dict[str, Any]) -> bool:
        return (
            abs(first["look_h"] - second["look_h"]) <= self.config.merge_h_threshold
            and abs(first["look_v"] - second["look_v"]) <= self.config.merge_v_threshold
            and abs(first["look_tilt"] - second["look_tilt"]) <= self.config.merge_tilt_threshold
            and abs(first["left_h"] - second["left_h"]) <= self.config.merge_h_threshold
            and abs(first["left_v"] - second["left_v"]) <= self.config.merge_v_threshold
            and abs(first["left_wingtip"] - second["left_wingtip"]) <= self.config.merge_wingtip_threshold
            and abs(first["right_h"] - second["right_h"]) <= self.config.merge_h_threshold
            and abs(first["right_v"] - second["right_v"]) <= self.config.merge_v_threshold
            and abs(first["right_wingtip"] - second["right_wingtip"]) <= self.config.merge_wingtip_threshold
        )

    def _segment_repeat_count(self, duration: float) -> int:
        unit = max(self.config.robot_repeat_unit_seconds, 1e-6)
        return max(1, int(round(duration / unit)))

    def _build_robot_motion_export(
        self,
        unified_segments: list[dict[str, Any]],
        *,
        source_name: str,
        fps: float,
    ) -> dict[str, Any]:
        neck_action: dict[str, Any] = {
            "type": "neek",
            "priority": self.config.robot_neck_priority,
        }
        wing_action: dict[str, Any] = {
            "name": "actions_1",
            "priority": self.config.robot_wing_priority,
        }
        step_debug: list[dict[str, Any]] = []

        pose_index = 1
        for segment_index, segment in enumerate(unified_segments, start=1):
            neck = self._segment_to_neck_command(segment)
            pose = self._segment_to_wing_pose(segment)
            repeat_count = int(segment.get("repeat_count", 1))
            for repeat_index in range(repeat_count):
                neck_action[f"cmd_hed_{pose_index}"] = neck["cmd_hed"]
                wing_action[f"pose_{pose_index}"] = pose
                step_debug.append(
                    {
                        "step_index": pose_index,
                        "segment_index": segment_index,
                        "segment_repeat_index": repeat_index + 1,
                        "neck": neck,
                        "pose": pose,
                    }
                )
                pose_index += 1

        return {
            "format": "soulin_robot_v2_human",
            "source_name": source_name,
            "mapping_strategy": self.config.mapping_strategy,
            "command_fps": round(float(fps), 6),
            "step_interval_seconds": round(1.0 / max(float(fps), 1e-6), 6),
            "preserve_frame_steps": self.config.preserve_frame_steps,
            "repeat_unit_seconds": self.config.robot_repeat_unit_seconds,
            "step_count": pose_index - 1,
            "neck_action": neck_action,
            "wing_action": wing_action,
            "segments": unified_segments,
            "steps": step_debug,
        }

    def _segment_to_neck_command(self, segment: dict[str, Any]) -> dict[str, Any]:
        angular_y = clamp(
            segment["look_v"] * self.config.robot_neck_y_gain,
            self.config.robot_neck_y_min,
            self.config.robot_neck_y_max,
        )
        angular_z = clamp(
            self.config.robot_neck_z_zero + segment["look_h"] * self.config.robot_neck_z_gain,
            self.config.robot_neck_z_min,
            self.config.robot_neck_z_max,
        )
        return {
            "type": "neek",
            "priority": self.config.robot_neck_priority,
            "cmd_hed": {
                "angular_y": round(angular_y, 3),
                "angular_z": round(angular_z, 3),
            },
        }

    def _segment_to_wing_pose(self, segment: dict[str, Any]) -> dict[str, float]:
        left_root = self._scale_signed_range(
            segment["left_h"],
            neg_input=max(abs(self.config.hand_h_limit), 1e-6),
            pos_input=max(abs(self.config.hand_h_limit), 1e-6),
            neg_output=abs(self.config.robot_wing_root_min),
            pos_output=self.config.robot_wing_root_max,
        )
        left_root *= 2.0
        right_root = self._scale_signed_range(
            segment["right_h"],
            neg_input=max(abs(self.config.hand_h_limit), 1e-6),
            pos_input=max(abs(self.config.hand_h_limit), 1e-6),
            neg_output=abs(self.config.robot_wing_root_min),
            pos_output=self.config.robot_wing_root_max,
        )
        right_root *= 2.0

        left_mid = self._scale_signed_range(
            segment["left_v"],
            neg_input=max(abs(self.config.hand_v_min), 1e-6),
            pos_input=max(abs(self.config.hand_v_max), 1e-6),
            neg_output=abs(self.config.robot_wing_mid_min),
            pos_output=self.config.robot_wing_mid_max,
        )
        right_mid = self._scale_signed_range(
            segment["right_v"],
            neg_input=max(abs(self.config.hand_v_min), 1e-6),
            pos_input=max(abs(self.config.hand_v_max), 1e-6),
            neg_output=abs(self.config.robot_wing_mid_min),
            pos_output=self.config.robot_wing_mid_max,
        )

        left_tip = self._scale_signed_range(
            segment["left_wingtip"],
            neg_input=max(abs(self.config.wingtip_limit), 1e-6),
            pos_input=max(abs(self.config.wingtip_limit), 1e-6),
            neg_output=abs(self.config.robot_wing_tip_min),
            pos_output=self.config.robot_wing_tip_max,
        )
        right_tip = self._scale_signed_range(
            segment["right_wingtip"],
            neg_input=max(abs(self.config.wingtip_limit), 1e-6),
            pos_input=max(abs(self.config.wingtip_limit), 1e-6),
            neg_output=abs(self.config.robot_wing_tip_min),
            pos_output=self.config.robot_wing_tip_max,
        )

        return {
            "l_root": round(clamp(left_root, self.config.robot_wing_root_min, self.config.robot_wing_root_max), 3),
            "r_root": round(clamp(right_root, self.config.robot_wing_root_min, self.config.robot_wing_root_max), 3),
            "l_mid": round(left_mid, 3),
            "r_mid": round(right_mid, 3),
            "l_tip": round(clamp(left_tip, self.config.robot_wing_tip_min, self.config.robot_wing_tip_max), 3),
            "r_tip": round(clamp(right_tip, self.config.robot_wing_tip_min, self.config.robot_wing_tip_max), 3),
        }

    @staticmethod
    def _scale_signed_range(
        value: float,
        *,
        neg_input: float,
        pos_input: float,
        neg_output: float,
        pos_output: float,
    ) -> float:
        if value >= 0.0:
            return clamp(value / max(pos_input, 1e-6), 0.0, 1.0) * pos_output
        return -clamp(abs(value) / max(neg_input, 1e-6), 0.0, 1.0) * neg_output

    def _merge_segments(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        merged: list[dict[str, Any]] = [items[0].copy()]
        for current in items[1:]:
            last = merged[-1]
            if self._segments_close(last, current):
                total_duration = last["duration"] + current["duration"]
                weight_last = last["duration"] / total_duration
                weight_current = current["duration"] / total_duration
                for key in ["h", "v", "tilt", "wingtip"]:
                    if key in last or key in current:
                        last[key] = round(last.get(key, 0.0) * weight_last + current.get(key, 0.0) * weight_current, 3)
                last["duration"] = round(total_duration, 3)
            else:
                merged.append(current.copy())
        for item in merged:
            item["text"] = self._segment_to_text(item)
        return merged

    def _segments_close(self, first: dict[str, Any], second: dict[str, Any]) -> bool:
        return (
            abs(first.get("h", 0.0) - second.get("h", 0.0)) <= self.config.merge_h_threshold
            and abs(first.get("v", 0.0) - second.get("v", 0.0)) <= self.config.merge_v_threshold
            and abs(first.get("tilt", 0.0) - second.get("tilt", 0.0)) <= self.config.merge_tilt_threshold
            and abs(first.get("wingtip", 0.0) - second.get("wingtip", 0.0)) <= self.config.merge_wingtip_threshold
        )

    def _segments_to_lines(self, segments: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
        return {
            channel: ",".join(item["text"] for item in channel_segments)
            for channel, channel_segments in segments.items()
        }

    @staticmethod
    def _navigation_to_text(navigation: NavigationCommand) -> str:
        return f"{navigation.x:.2f}:{navigation.y:.2f}:{navigation.z:.2f}:{navigation.speed:.2f}"

    @staticmethod
    def _segment_to_text(item: dict[str, Any]) -> str:
        duration = item["duration"]
        if item["command"] == "look":
            return f"look:{item['h']:.1f}:{item['v']:.1f}:{item['tilt']:.1f}:{duration:.2f}"
        return f"{item['command']}:{item['h']:.1f}:{item['v']:.1f}:{item['wingtip']:.1f}:{duration:.2f}"

    @staticmethod
    def _avg(frames: list[CommandFrame], attr: str) -> float:
        return round(sum(getattr(frame, attr) for frame in frames) / max(len(frames), 1), 4)

    @staticmethod
    def _stabilize_scalar(previous: float, current: float, *, alpha: float, delta_limit: float) -> float:
        blended = previous * (1.0 - alpha) + current * alpha
        lower = previous - delta_limit
        upper = previous + delta_limit
        return clamp(blended, lower, upper)

    @staticmethod
    def _point(keypoints: dict[str, Keypoint], name: str) -> Point | None:
        point = keypoints.get(name)
        if point is None:
            return None
        return (point.x, point.y)

    @staticmethod
    def _point3(keypoints: dict[str, Keypoint], name: str) -> Point3 | None:
        point = keypoints.get(name)
        if point is None:
            return None
        return (point.x, point.y, 0.0 if point.z is None else point.z)

    @staticmethod
    def _shoulder_tilt_deg(keypoints: dict[str, Keypoint]) -> float:
        left = ActionCommandMapper._point(keypoints, "left_shoulder")
        right = ActionCommandMapper._point(keypoints, "right_shoulder")
        if not left or not right:
            return 0.0
        vec = (right[0] - left[0], right[1] - left[1])
        return math.degrees(math.atan2(-vec[1], max(abs(vec[0]), 1e-6))) * 0.35

    @staticmethod
    def _ear_tilt_deg(keypoints: dict[str, Keypoint]) -> float:
        left = ActionCommandMapper._point(keypoints, "left_ear")
        right = ActionCommandMapper._point(keypoints, "right_ear")
        if not left or not right:
            return 0.0
        vec = (right[0] - left[0], right[1] - left[1])
        return math.degrees(math.atan2(-vec[1], max(abs(vec[0]), 1e-6))) * 0.4

    def _head_tilt_proxy_deg(self, keypoints: dict[str, Keypoint], pose: PoseFeatures) -> float:
        if pose.is_3d and abs(pose.head_roll) > 1e-3:
            return math.degrees(pose.head_roll)
        ear_tilt = self._ear_tilt_deg(keypoints)
        if abs(ear_tilt) > 1e-3:
            return ear_tilt
        return self._shoulder_tilt_deg(keypoints) + pose.fore_asymmetry * 4.0

    def _head_vertical_deg(self, keypoints: dict[str, Keypoint], pose: PoseFeatures, baseline: dict[str, float]) -> float:
        neck = self._point3(keypoints, "neck")
        nose = self._point3(keypoints, "nose")
        if not neck or not nose:
            if pose.is_3d and pose.head_pitch_angle is not None:
                return clamp(12.0 + math.degrees(pose.head_pitch_angle), 0.0, self.config.look_v_limit)
            return clamp(max(0.0, pose.head_pitch) * self.config.look_v_limit, 0.0, self.config.look_v_limit)
        lift = self._head_lift_measure(neck, nose, pose)
        return (lift - baseline["lift"]) * 120.0

    @staticmethod
    def _elbow_bend_deg(
        shoulder: Point | Point3 | None,
        elbow: Point | Point3 | None,
        paw: Point | Point3 | None,
    ) -> float | None:
        if not shoulder or not elbow or not paw:
            return None
        a = tuple(shoulder[index] - elbow[index] for index in range(len(elbow)))
        b = tuple(paw[index] - elbow[index] for index in range(len(elbow)))
        norm_a = math.sqrt(sum(value * value for value in a))
        norm_b = math.sqrt(sum(value * value for value in b))
        if norm_a < 1e-6 or norm_b < 1e-6:
            return None
        cosine = clamp(sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b), -1.0, 1.0)
        angle = math.degrees(math.acos(cosine))
        return 180.0 - angle

    @staticmethod
    def _dot3(a: Point3, b: Point3) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def _norm3(value: Point3) -> float:
        return math.sqrt(value[0] * value[0] + value[1] * value[1] + value[2] * value[2])

    @staticmethod
    def _unit3(value: Point3, *, fallback: Point3) -> Point3:
        norm = ActionCommandMapper._norm3(value)
        if norm < 1e-6:
            return fallback
        return (value[0] / norm, value[1] / norm, value[2] / norm)

    @staticmethod
    def _median_point(points: list[Point]) -> Point:
        return (
            statistics.median(point[0] for point in points),
            statistics.median(point[1] for point in points),
        )

    @staticmethod
    def _median_point3(points: list[Point3]) -> Point3:
        return (
            statistics.median(point[0] for point in points),
            statistics.median(point[1] for point in points),
            statistics.median(point[2] for point in points),
        )

    @staticmethod
    def _average_axis2(points: list[Point], *, fallback: Point) -> Point:
        if not points:
            return fallback
        avg = (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )
        norm = math.hypot(avg[0], avg[1])
        if norm < 1e-6:
            return fallback
        return (avg[0] / norm, avg[1] / norm)

    @staticmethod
    def _average_axis3(points: list[Point3], *, fallback: Point3) -> Point3:
        if not points:
            return fallback
        avg = (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
            sum(point[2] for point in points) / len(points),
        )
        return ActionCommandMapper._unit3(avg, fallback=fallback)

    @staticmethod
    def _project_to_plane3(value: Point3, normal: Point3) -> Point3:
        scale = ActionCommandMapper._dot3(value, normal)
        return (
            value[0] - normal[0] * scale,
            value[1] - normal[1] * scale,
            value[2] - normal[2] * scale,
        )

    def _forward_measure(self, rel_2d: Point, rel_3d: Point3, pose: PoseFeatures) -> float:
        if pose.is_3d and pose.body_axis_3d is not None:
            return self._dot3(rel_3d, pose.body_axis_3d) / max(pose.body_length, 1e-6)
        return (rel_2d[0] * pose.body_axis[0] + rel_2d[1] * pose.body_axis[1]) / max(pose.body_length, 1e-6)

    def _human_arm_measures(
        self,
        shoulder: Point3 | None,
        wrist: Point3 | None,
        forward_axis: Point3,
        up_axis: Point3,
        torso_length: float,
        default_forward: float,
        default_lift: float,
    ) -> tuple[float, float]:
        if not shoulder or not wrist:
            return default_forward, default_lift
        rel = (wrist[0] - shoulder[0], wrist[1] - shoulder[1], wrist[2] - shoulder[2])
        forward = self._dot3(rel, forward_axis) / max(torso_length, 1e-6)
        lift = self._dot3(rel, up_axis) / max(torso_length, 1e-6)
        return forward, lift

    def _limb_drop_measure(self, shoulder: Point3, paw: Point3, pose: PoseFeatures) -> float:
        rel = (paw[0] - shoulder[0], paw[1] - shoulder[1], paw[2] - shoulder[2])
        if pose.is_3d and pose.up_axis_3d is not None:
            return -self._dot3(rel, pose.up_axis_3d) / max(pose.body_length, 1e-6)
        return (paw[1] - shoulder[1]) / max(pose.body_length, 1e-6)

    def _head_lift_measure(self, neck: Point3, nose: Point3, pose: PoseFeatures) -> float:
        rel = (nose[0] - neck[0], nose[1] - neck[1], nose[2] - neck[2])
        if pose.is_3d and pose.up_axis_3d is not None:
            return self._dot3(rel, pose.up_axis_3d) / max(pose.body_length, 1e-6)
        return (neck[1] - nose[1]) / max(pose.body_length, 1e-6)


class _HumanExportStream:
    def __init__(
        self,
        *,
        mapper: ActionCommandMapper,
        source_name: str,
        source_schema: str,
        fps: float,
        keypoint_names: list[str] | None,
    ):
        self.mapper = mapper
        self.source_name = source_name
        self.source_schema = source_schema
        self.fps = float(fps)
        self.keypoint_names = keypoint_names
        self.sequence_frames: list[dict[str, Any]] = []
        self.command_frames: list[CommandFrame] = []
        self.prev_pose: HumanPoseFeatures | None = None
        self.prev_command: CommandFrame | None = None

    @property
    def step_count(self) -> int:
        return len(self.command_frames)

    def consume_frame(self, frame: dict[str, Any]) -> RobotMotionStep | None:
        timestamp = float(frame.get("t", len(self.sequence_frames) / max(self.fps, 1e-6)))
        keypoints = canonicalize_keypoints(
            frame.get("keypoints", frame),
            keypoint_names=self.keypoint_names,
            schema=self.source_schema,
        )
        world_keypoints = canonicalize_keypoints(
            frame.get("world_keypoints", frame.get("keypoints", frame)),
            keypoint_names=self.keypoint_names,
            schema=self.source_schema,
        )
        pose = self.mapper._extract_human_pose(
            keypoints,
            timestamp=timestamp,
            prev_pose=self.prev_pose,
            world_keypoints=world_keypoints,
        )
        command = self.mapper._human_pose_to_command(pose, self.prev_command)

        stored_frame = dict(frame)
        stored_frame["t"] = round(timestamp, 6)
        self.sequence_frames.append(stored_frame)
        self.command_frames.append(command)
        self.prev_pose = pose
        self.prev_command = command

        if not self.mapper.config.preserve_frame_steps:
            return None

        segment = self.mapper._command_frame_to_unified_segment(command, fps=self.fps)
        neck = self.mapper._segment_to_neck_command(segment)["cmd_hed"]
        pose_payload = self.mapper._segment_to_wing_pose(segment)
        return RobotMotionStep(
            step_index=len(self.command_frames),
            timestamp=round(timestamp, 6),
            neck=neck,
            pose=pose_payload,
        )

    def build_sequence(self) -> dict[str, Any]:
        return {
            "name": self.source_name,
            "schema": self.source_schema,
            "fps": round(self.fps, 6),
            "frames": self.sequence_frames,
        }

    def finalize(self) -> dict[str, Any]:
        navigation = NavigationCommand(
            x=0.0,
            y=0.0,
            z=0.0,
            speed=0.0,
            path_type="straight",
        )
        segments = self.mapper._segment_frames(self.command_frames, fps=self.fps)
        unified_segments = self.mapper._segment_frames_unified(self.command_frames, fps=self.fps)
        channel_lines = self.mapper._segments_to_lines(segments)
        channel_lines["wait"] = ""
        parser_ready = "\n".join(
            [
                "empty",
                channel_lines["look"] or "empty",
                channel_lines["waveleft"] or "empty",
                channel_lines["waveright"] or "empty",
                channel_lines["wait"] or "empty",
                navigation.path_type,
            ]
        ) + "\n"
        return {
            "source_name": self.source_name,
            "source_schema": self.source_schema,
            "fps": round(self.fps, 6),
            "segment_duration": self.mapper.config.segment_duration,
            "mapping_strategy": self.mapper.config.mapping_strategy,
            "navigation_enabled": False,
            "config": asdict(self.mapper.config),
            "navigation": asdict(navigation),
            "frames": [asdict(frame) for frame in self.command_frames],
            "segments": segments,
            "unified_segments": unified_segments,
            "channels": channel_lines,
            "parser_ready_text": parser_ready,
            "robot_motion": self.mapper._build_robot_motion_export(
                unified_segments,
                source_name=self.source_name,
                fps=self.fps,
            ),
        }
