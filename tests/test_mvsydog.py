from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from soulin_mapper import ActionCommandMapper, SoulinMapper, load_mvsydog_bvh_sequence


BVH_HEADER = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Spine1
    {
      OFFSET 1 0 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Neck
      {
        OFFSET 1 0 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT Head
        {
          OFFSET 1 0 0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT Nose
          {
            OFFSET 1 0 0
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
          JOINT Chin
          {
            OFFSET 1 0 -1
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
          JOINT LeftEye
          {
            OFFSET 0 1 0
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
          JOINT RightEye
          {
            OFFSET 0 -1 0
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
          JOINT LeftEarBase
          {
            OFFSET 0 1 1
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftEarTip
            {
              OFFSET 0 0 1
              CHANNELS 3 Zrotation Xrotation Yrotation
              End Site
              {
                OFFSET 0 0 0
              }
            }
          }
          JOINT RightEarBase
          {
            OFFSET 0 -1 1
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightEarTip
            {
              OFFSET 0 0 1
              CHANNELS 3 Zrotation Xrotation Yrotation
              End Site
              {
                OFFSET 0 0 0
              }
            }
          }
        }
      }
      JOINT LeftShoulder
      {
        OFFSET 0 1 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftArm
        {
          OFFSET 1 0 0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT LeftForeArm
          {
            OFFSET 1 0 0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT LeftHand
            {
              OFFSET 1 0 0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT LeftHandSite
              {
                OFFSET 1 0 0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                  OFFSET 0 0 0
                }
              }
            }
          }
        }
      }
      JOINT RightShoulder
      {
        OFFSET 0 -1 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightArm
        {
          OFFSET 1 0 0
          CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT RightForeArm
          {
            OFFSET 1 0 0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT RightHand
            {
              OFFSET 1 0 0
              CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT RightHandSite
              {
                OFFSET 1 0 0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                  OFFSET 0 0 0
                }
              }
            }
          }
        }
      }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 0 1 -1
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 1 0 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftFoot
      {
        OFFSET 1 0 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT LeftFootSite
        {
          OFFSET 1 0 0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0 0 0
          }
        }
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET 0 -1 -1
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 1 0 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightFoot
      {
        OFFSET 1 0 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT RightFootSite
        {
          OFFSET 1 0 0
          CHANNELS 3 Zrotation Xrotation Yrotation
          End Site
          {
            OFFSET 0 0 0
          }
        }
      }
    }
  }
  JOINT Tail
  {
    OFFSET -1 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Tail1
    {
      OFFSET -1 0 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Tail1Site
      {
        OFFSET -1 0 0
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 0 0 0
        }
      }
    }
  }
}
"""


def _build_bvh_text() -> str:
    channel_count = 0
    for line in BVH_HEADER.splitlines():
        parts = line.strip().split()
        if parts[:1] == ["CHANNELS"]:
            channel_count += int(parts[1])
    frame0 = ["0"] * channel_count
    frame1 = ["0"] * channel_count
    frame1[0] = "1"
    return (
        BVH_HEADER
        + "MOTION\n"
        + "Frames: 2\n"
        + "Frame Time: 0.1\n"
        + " ".join(frame0)
        + "\n"
        + " ".join(frame1)
        + "\n"
    )


def _build_repeated_non_root_bvh_text() -> str:
    channel_count = 0
    root_channel_count = 0
    first_channels = True
    for line in BVH_HEADER.splitlines():
        parts = line.strip().split()
        if parts[:1] == ["CHANNELS"]:
            channel_count += int(parts[1])
            if first_channels:
                root_channel_count = int(parts[1])
                first_channels = False
    child_channel_count = channel_count - root_channel_count

    frame0 = ["0"] * channel_count
    frame1 = ["0"] * channel_count
    frame1[0] = "1"
    frame1[6] = "5"

    def repeat_non_root(frame: list[str]) -> str:
        root = frame[:root_channel_count]
        child = frame[root_channel_count:]
        return " ".join(root + child * 14)

    return (
        BVH_HEADER
        + "MOTION\n"
        + "Frames: 2\n"
        + "Frame Time: 0.1\n"
        + repeat_non_root(frame0)
        + "\n"
        + repeat_non_root(frame1)
        + "\n"
    )


class MVSyDogLoaderTests(unittest.TestCase):
    def test_bvh_loader_outputs_canonical_3d_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mini.bvh"
            path.write_text(_build_bvh_text(), encoding="utf-8")
            sequence = load_mvsydog_bvh_sequence(path, name="mini")

        self.assertEqual(sequence["source_dataset"], "MV-SyDog")
        self.assertEqual(sequence["fps"], 10.0)
        self.assertEqual(len(sequence["frames"]), 2)

        frame0 = sequence["frames"][0]["keypoints"]
        frame1 = sequence["frames"][1]["keypoints"]
        for name in [
            "neck",
            "nose",
            "left_shoulder",
            "right_shoulder",
            "left_front_paw",
            "right_front_paw",
            "left_back_paw",
            "right_back_paw",
            "root_tail",
        ]:
            self.assertIn(name, frame0)
            self.assertEqual(len(frame0[name]), 4)
            self.assertIsNotNone(frame0[name][2])

        self.assertAlmostEqual(frame1["nose"][0] - frame0["nose"][0], 1.0, places=5)
        self.assertAlmostEqual(frame1["left_front_paw"][0] - frame0["left_front_paw"][0], 1.0, places=5)

    def test_bvh_sequence_maps_to_soulin_and_action_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mini.bvh"
            path.write_text(_build_bvh_text(), encoding="utf-8")
            sequence = load_mvsydog_bvh_sequence(path, name="mini")

        robot = SoulinMapper().map_sequence(sequence, include_debug=True)
        commands = ActionCommandMapper().export_sequence(sequence)

        self.assertEqual(robot["frame_count"], 2)
        self.assertEqual(len(commands["frames"]), 2)
        self.assertIn("look:", commands["parser_ready_text"])

    def test_bvh_loader_accepts_repeated_non_root_motion_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mini_repeated.bvh"
            path.write_text(_build_repeated_non_root_bvh_text(), encoding="utf-8")
            sequence = load_mvsydog_bvh_sequence(path, name="mini_repeated")

        self.assertEqual(len(sequence["frames"]), 2)
        frame0 = sequence["frames"][0]["keypoints"]
        frame1 = sequence["frames"][1]["keypoints"]
        self.assertGreater(frame1["nose"][0] - frame0["nose"][0], 0.9)
        self.assertGreater(frame1["neck"][1], frame0["neck"][1])


if __name__ == "__main__":
    unittest.main()
