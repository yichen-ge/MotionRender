from __future__ import annotations

from pathlib import Path

import inspect
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

import h5py
import numpy as np
for _name, _value in (("bool", np.bool_), ("int", int), ("float", float), ("complex", complex), ("object", object), ("unicode", str), ("str", str)):
    if not hasattr(np, _name):
        setattr(np, _name, _value)
import smplx
import torch
from scipy.ndimage import gaussian_filter

from ..skeletons import get_skeleton_spec, snapmogen_to_smpl22
from . import config
from .smplify import SMPLify3D


def motion_temporal_filter(motion: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    motion = motion.reshape(motion.shape[0], -1)
    for index in range(motion.shape[1]):
        motion[:, index] = gaussian_filter(motion[:, index], sigma=sigma, mode="nearest")
    return motion.reshape(-1, motion.shape[1] // 3, 3)


class MotionToVertices:
    def __init__(
        self,
        num_frames: int,
        device: torch.device,
        num_smplify_iters: int = 150,
        joint_category: str = "AMASS",
        num_joints: int = 22,
        use_lbfgs: bool = True,
        assets_dir: Path | None = None,
    ):
        self.device = device
        self.batch_size = num_frames
        self.num_joints = num_joints
        self.joint_category = joint_category

        assets_root = Path(assets_dir) if assets_dir is not None else config.get_render_deps_root()
        required = ("smpl/SMPL_NEUTRAL.pkl", "smpl_models/neutral_smpl_mean_params.h5", "smpl_models/gmm_08.pkl")
        missing = [str(assets_root / name) for name in required if not (assets_root / name).is_file()]
        if missing:
            raise FileNotFoundError("Missing SMPL fitting assets: " + ", ".join(missing))
        smpl_model = smplx.create(
            str(assets_root),
            model_type="smpl",
            gender="neutral",
            ext="pkl",
            batch_size=self.batch_size,
        ).to(self.device)

        with h5py.File(assets_root / "smpl_models/neutral_smpl_mean_params.h5", "r") as handle:
            self.init_mean_pose = (
                torch.from_numpy(handle["pose"][:])
                .unsqueeze(0)
                .repeat(self.batch_size, 1)
                .float()
                .to(self.device)
            )
            self.init_mean_shape = (
                torch.from_numpy(handle["shape"][:])
                .unsqueeze(0)
                .repeat(self.batch_size, 1)
                .float()
                .to(self.device)
            )

        self.cam_trans_zero = torch.zeros(1, 3, device=self.device)
        self.smplify = SMPLify3D(
            smplxmodel=smpl_model,
            batch_size=self.batch_size,
            joints_category=self.joint_category,
            num_iters=num_smplify_iters,
            device=self.device,
            use_lbfgs=use_lbfgs,
            assets_dir=assets_root,
        )

    def fit(self, joints: np.ndarray) -> np.ndarray:
        keypoints_3d = torch.as_tensor(joints, dtype=torch.float32, device=self.device)
        pred_betas = self.init_mean_shape
        pred_pose = self.init_mean_pose
        pred_cam_t = self.cam_trans_zero
        confidence_input = torch.ones(self.num_joints, device=self.device)

        vertices, _joints, _pose, _betas, cam_t, _loss = self.smplify(
            pred_pose.detach(),
            pred_betas.detach(),
            pred_cam_t.detach(),
            keypoints_3d,
            conf_3d=confidence_input,
        )
        world_vertices = vertices + cam_t
        return world_vertices.detach().cpu().numpy()


def fit_motion_to_vertices(
    joints: np.ndarray,
    dataset: str,
    device: torch.device,
    num_smplify_iters: int = 150,
    sigma: float = 0.0,
    scale: float | None = None,
    assets_dir: Path | None = None,
) -> np.ndarray:
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"Expected joints shaped [T, J, 3], got {joints.shape}.")

    spec = get_skeleton_spec(dataset)
    if joints.shape[1] != len(spec.joint_names) or len(joints) == 0 or not np.isfinite(joints).all():
        raise ValueError(f"Expected nonempty finite {dataset} motion with {len(spec.joint_names)} joints.")
    coordinate_scale = spec.render_scale if scale is None else float(scale)
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("scale must be finite and positive.")
    motion = joints.astype(np.float32, copy=True)
    motion[:, :, 1] -= motion[:, :, 1].min()
    if sigma > 0:
        motion = motion_temporal_filter(motion, sigma=sigma)

    if dataset == "humanml3d":
        fitter = MotionToVertices(
            num_frames=motion.shape[0],
            device=device,
            num_smplify_iters=num_smplify_iters,
            joint_category="AMASS",
            num_joints=22,
            assets_dir=assets_dir,
        )
        return fitter.fit(motion * coordinate_scale)

    if dataset == "snapmogen":
        mapped = snapmogen_to_smpl22(motion) * coordinate_scale
        fitter = MotionToVertices(
            num_frames=mapped.shape[0],
            device=device,
            num_smplify_iters=num_smplify_iters,
            joint_category="AMASS",
            num_joints=22,
            assets_dir=assets_dir,
        )
        return fitter.fit(mapped)

    raise ValueError(f"Unsupported dataset for SMPL fitting: {dataset}")
