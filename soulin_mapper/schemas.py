from __future__ import annotations

import re

AP10K_KEYPOINT_NAMES = [
    "left_eye",
    "right_eye",
    "nose",
    "neck",
    "root_tail",
    "left_shoulder",
    "left_elbow",
    "left_front_paw",
    "right_shoulder",
    "right_elbow",
    "right_front_paw",
    "left_hip",
    "left_knee",
    "left_back_paw",
    "right_hip",
    "right_knee",
    "right_back_paw",
]

DIGIDOGS_32_KEYPOINT_NAMES = [
    "root",
    "spine01",
    "spine02",
    "neck",
    "head",
    "lShoulder",
    "lArm",
    "lForearm",
    "lWrist",
    "lHand",
    "rShoulder",
    "rArm",
    "rForearm",
    "rWrist",
    "rHand",
    "lHip",
    "lKnee",
    "lAnkle",
    "lFoot",
    "rHip",
    "rKnee",
    "rAnkle",
    "rFoot",
    "tailBase",
    "tailMid",
    "tailEnd",
    "nose",
    "chin",
    "lEarInner",
    "rEarInner",
    "lEarOuter",
    "rEarOuter",
]

_ALIASES = {
    "left_eye": "left_eye",
    "right_eye": "right_eye",
    "nose": "nose",
    "neck": "neck",
    "throat": "throat",
    "withers": "withers",
    "root_tail": "root_tail",
    "root_of_tail": "root_tail",
    "tail_base": "root_tail",
    "tailbase": "root_tail",
    "tail_root": "root_tail",
    "left_shoulder": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "left_elbow": "left_elbow",
    "right_elbow": "right_elbow",
    "left_wrist": "left_front_paw",
    "right_wrist": "right_front_paw",
    "left_hand": "left_front_paw",
    "right_hand": "right_front_paw",
    "left_front_paw": "left_front_paw",
    "left_fore_paw": "left_front_paw",
    "left_front_ankle": "left_front_paw",
    "right_front_paw": "right_front_paw",
    "right_fore_paw": "right_front_paw",
    "right_front_ankle": "right_front_paw",
    "left_hip": "left_hip",
    "right_hip": "right_hip",
    "left_knee": "left_knee",
    "right_knee": "right_knee",
    "left_back_paw": "left_back_paw",
    "left_hind_paw": "left_back_paw",
    "left_back_ankle": "left_back_paw",
    "right_back_paw": "right_back_paw",
    "right_hind_paw": "right_back_paw",
    "right_back_ankle": "right_back_paw",
    "left_ear": "left_ear",
    "right_ear": "right_ear",
    "left_earbase": "left_ear",
    "right_earbase": "right_ear",
    "left_ear_base": "left_ear",
    "right_ear_base": "right_ear",
    "chin": "chin",
    "lshoulder": "left_shoulder",
    "rshoulder": "right_shoulder",
    "larm": "left_elbow",
    "rarm": "right_elbow",
    "lforearm": "left_elbow",
    "rforearm": "right_elbow",
    "lwrist": "left_front_paw",
    "rwrist": "right_front_paw",
    "lhand": "left_front_paw",
    "rhand": "right_front_paw",
    "lhip": "left_hip",
    "rhip": "right_hip",
    "lknee": "left_knee",
    "rknee": "right_knee",
    "llowerleg": "left_knee",
    "rlowerleg": "right_knee",
    "lankle": "left_back_paw",
    "rankle": "right_back_paw",
    "lfoot": "left_back_paw",
    "rfoot": "right_back_paw",
    "tailmid": "tail_mid",
    "tailend": "tail_tip",
    "learinner": "left_ear",
    "rearinner": "right_ear",
    "learouter": "left_ear",
    "rearouter": "right_ear",
}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def canonical_keypoint_name(name: str) -> str | None:
    key = normalize_name(name)
    return _ALIASES.get(key)


def names_for_schema(schema: str | None) -> list[str] | None:
    if schema is None:
        return None
    normalized = normalize_name(schema)
    if normalized in {"ap10k", "ap_10k", "ap10k_17"}:
        return AP10K_KEYPOINT_NAMES
    if normalized in {"digidogs32", "digidogs_32", "digidogs"}:
        return DIGIDOGS_32_KEYPOINT_NAMES
    return None
