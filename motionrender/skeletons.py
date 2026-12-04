from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SkeletonSpec:
    name: str
    joint_names: tuple[str, ...]
    kinematic_tree: tuple[tuple[int, ...], ...]
    root_idx: int
    left_shoulder_idx: int
    right_shoulder_idx: int
    left_hip_idx: int
    right_hip_idx: int
    floor_joint_indices: tuple[int, ...]
    render_scale: float = 1.0
    default_fps: int = 20


HUMANML3D_JOINT_NAMES = (
    "root",
    "RH",
    "LH",
    "BP",
    "RK",
    "LK",
    "BT",
    "RMrot",
    "LMrot",
    "BLN",
    "RF",
    "LF",
    "BMN",
    "RSI",
    "LSI",
    "BUN",
    "RS",
    "LS",
    "RE",
    "LE",
    "RW",
    "LW",
)

HUMANML3D_KINEMATIC_TREE = (
    (0, 2, 5, 8, 11),
    (0, 1, 4, 7, 10),
    (0, 3, 6, 9, 12, 15),
    (9, 14, 17, 19, 21),
    (9, 13, 16, 18, 20),
)

SNAPMOGEN_JOINT_NAMES = (
    "ROOT",
    "C_spine0001_bind_JNT",
    "C_spine0002_bind_JNT",
    "C_spine0003_bind_JNT",
    "C_neck0001_bind_JNT",
    "C_neck0002_bind_JNT",
    "C_head_bind_JNT",
    "L_clavicle_bind_JNT",
    "L_armUpper0001_bind_JNT",
    "L_armLower0001_bind_JNT",
    "L_hand0001_bind_JNT",
    "R_clavicle_bind_JNT",
    "R_armUpper0001_bind_JNT",
    "R_armLower0001_bind_JNT",
    "R_hand0001_bind_JNT",
    "C_pelvis0001_bind_JNT",
    "L_legUpper0001_bind_JNT",
    "L_legLower0001_bind_JNT",
    "L_foot0001_bind_JNT",
    "L_foot0002_bind_JNT",
    "R_legUpper0001_bind_JNT",
    "R_legLower0001_bind_JNT",
    "R_foot0001_bind_JNT",
    "R_foot0002_bind_JNT",
)

SNAPMOGEN_KINEMATIC_TREE = (
    (0, 1, 2, 3, 4, 5, 6),
    (3, 7, 8, 9, 10),
    (3, 11, 12, 13, 14),
    (0, 15, 16, 17, 18, 19),
    (15, 20, 21, 22, 23),
)

SKELETON_SPECS = {
    "humanml3d": SkeletonSpec(
        name="humanml3d",
        joint_names=HUMANML3D_JOINT_NAMES,
        kinematic_tree=HUMANML3D_KINEMATIC_TREE,
        root_idx=0,
        left_shoulder_idx=17,
        right_shoulder_idx=16,
        left_hip_idx=2,
        right_hip_idx=1,
        floor_joint_indices=(7, 8, 10, 11),
        render_scale=1.0,
        default_fps=20,
    ),
    "snapmogen": SkeletonSpec(
        name="snapmogen",
        joint_names=SNAPMOGEN_JOINT_NAMES,
        kinematic_tree=SNAPMOGEN_KINEMATIC_TREE,
        root_idx=0,
        left_shoulder_idx=8,
        right_shoulder_idx=12,
        left_hip_idx=16,
        right_hip_idx=20,
        floor_joint_indices=(18, 19, 22, 23),
        render_scale=0.02,
        default_fps=30,
    ),
}


def get_skeleton_spec(dataset: str) -> SkeletonSpec:
    try:
        return SKELETON_SPECS[dataset]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset}") from exc


def infer_dataset(npy_path: Path, array: np.ndarray) -> str:
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(
            f"Cannot infer dataset from {npy_path}: expected joint array shaped [T, J, 3], got {array.shape}."
        )
    if array.shape[1] == 22:
        return "humanml3d"
    if array.shape[1] == 24:
        return "snapmogen"
    raise ValueError(
        f"Cannot infer dataset from {npy_path}: unsupported joint count {array.shape[1]}."
    )


SNAPMOGEN_SMPL_MAPPING_VERSION = "observed_smpl22_v1"

# Native SnapMoGen indices in SMPL order, ending at the left/right wrists.
SNAPMOGEN_TO_SMPL22 = (
    0, 16, 20, 1, 17, 21, 2, 18, 22, 3, 19, 23,
    4, 7, 11, 6, 8, 12, 9, 13, 10, 14,
)


def snapmogen_to_smpl22(joints: np.ndarray) -> np.ndarray:
    """Map observed SnapMoGen joints to the first 22 SMPL joints.

    SnapMoGen has wrist joints but no separate SMPL hand endpoints (22, 23).
    Exclude those unobserved endpoints rather than constraining them to wrists.
    """
    if joints.ndim != 3 or joints.shape[1:] != (24, 3):
        raise ValueError(
            f"Expected SnapMoGen joints shaped [T, 24, 3], got {joints.shape}."
        )

    out = joints[:, SNAPMOGEN_TO_SMPL22, :].copy()
    pelvis = 0.5 * (joints[:, 0] + joints[:, 15])
    out[:, 0] = pelvis
    return out
