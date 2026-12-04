from __future__ import annotations

import os
from pathlib import Path


def get_render_deps_root() -> Path:
    return Path(
        os.environ.get(
            "MOTIONRENDER_ASSETS",
            str(Path(__file__).resolve().parents[2] / "assets"),
        )
    ).expanduser()


RENDER_DEPS_ROOT = get_render_deps_root()
SMPL_MODEL_DIR = str(RENDER_DEPS_ROOT)
GMM_MODEL_DIR = str(RENDER_DEPS_ROOT / "smpl_models")
SMPL_MEAN_FILE = str(RENDER_DEPS_ROOT / "smpl_models" / "neutral_smpl_mean_params.h5")
PART_SEG_DIR = str(RENDER_DEPS_ROOT / "smpl_models" / "smplx_parts_segm.pkl")

# Map joints Name to SMPL joints idx
JOINT_MAP = {
    "MidHip": 0,
    "LHip": 1,
    "LKnee": 4,
    "LAnkle": 7,
    "LFoot": 10,
    "RHip": 2,
    "RKnee": 5,
    "RAnkle": 8,
    "RFoot": 11,
    "LShoulder": 16,
    "LElbow": 18,
    "LWrist": 20,
    "LHand": 22,
    "RShoulder": 17,
    "RElbow": 19,
    "RWrist": 21,
    "RHand": 23,
    "spine1": 3,
    "spine2": 6,
    "spine3": 9,
    "Neck": 12,
    "Head": 15,
    "LCollar": 13,
    "Rcollar": 14,
    "Nose": 24,
    "REye": 26,
    "LEye": 26,
    "REar": 27,
    "LEar": 28,
    "LHeel": 31,
    "RHeel": 34,
    "OP RShoulder": 17,
    "OP LShoulder": 16,
    "OP RHip": 2,
    "OP LHip": 1,
    "OP Neck": 12,
}

FULL_SMPL_IDX = range(24)

AMASS_JOINT_MAP = {
    "MidHip": 0,
    "LHip": 1,
    "LKnee": 4,
    "LAnkle": 7,
    "LFoot": 10,
    "RHip": 2,
    "RKnee": 5,
    "RAnkle": 8,
    "RFoot": 11,
    "LShoulder": 16,
    "LElbow": 18,
    "LWrist": 20,
    "RShoulder": 17,
    "RElbow": 19,
    "RWrist": 21,
    "spine1": 3,
    "spine2": 6,
    "spine3": 9,
    "Neck": 12,
    "Head": 15,
}

AMASS_IDX = range(22)
AMASS_SMPL_IDX = range(22)

