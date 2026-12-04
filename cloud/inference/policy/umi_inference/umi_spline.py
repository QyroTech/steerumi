#!/usr/bin/env python3
"""Resample EEF trajectories on a uniform time grid.

Positions use CubicSpline, xyzw orientations use SO(3) RotationSpline,
and gripper commands use shape-preserving PCHIP. An upsample factor N
produces (H - 1) * N + 1 samples and preserves the original knots."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline

__all__ = ["resample_pose_chunk", "num_samples_for"]


def _canon_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    """Unit-normalise and canonicalise [qx,qy,qz,qw] to qw >= 0 (matches umi_decode)."""
    quat = np.asarray(quat, dtype=np.float32)
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    return np.where(quat[..., 3:4] < 0, -quat, quat).astype(np.float32)


def num_samples_for(horizon: int, upsample: int = 4, num_out: int | None = None) -> int:
    """Return the resampled length, preserving H when interpolation is disabled."""
    if horizon < 2:
        return int(horizon)
    m = int(num_out) if num_out is not None else max(int(upsample), 1) * (horizon - 1) + 1
    return m if m > horizon else int(horizon)


def resample_pose_chunk(
    pos: np.ndarray,
    quat_xyzw: np.ndarray,
    gripper: np.ndarray,
    upsample: int = 4,
    num_out: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample positions [H, 3], xyzw quaternions [H, 4], and gripper [H].
    
    Return positions [M, 3], unit xyzw quaternions [M, 4], gripper [M], and
    times [M] in original-step units [0, H - 1]. num_out overrides upsample;
    short chunks and grids no denser than the input preserve the input length."""
    pos = np.asarray(pos, dtype=np.float32)
    quat_xyzw = _canon_quat_xyzw(quat_xyzw)
    gripper = np.asarray(gripper, dtype=np.float32).reshape(-1)
    horizon = pos.shape[0]
    t_src = np.arange(horizon, dtype=np.float64)

    m = num_samples_for(horizon, upsample, num_out)

    # Need >=2 knots to spline, and no work if the target grid isn't denser than the chunk.
    if horizon < 2 or m <= horizon:
        return pos, quat_xyzw, gripper, t_src.astype(np.float32)

    t_dst = np.linspace(0.0, horizon - 1.0, m)
    pos_i = CubicSpline(t_src, pos, axis=0)(t_dst).astype(np.float32)
    rots = Rotation.from_quat(quat_xyzw)  # scipy quaternions are scalar-last [x,y,z,w]
    quat_i = _canon_quat_xyzw(RotationSpline(t_src, rots)(t_dst).as_quat())
    grip_i = PchipInterpolator(t_src, gripper)(t_dst).astype(np.float32)
    return pos_i, quat_i, grip_i, t_dst.astype(np.float32)
