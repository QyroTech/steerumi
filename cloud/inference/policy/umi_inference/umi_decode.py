#!/usr/bin/env python3
"""NumPy pose and action conversions adapted from OpenPI UMI training utilities.

Actions contain relative xyz, rotation, and absolute gripper distance.
Rotation supports rot6d, quaternion xyzw, and axis-angle. Absolute targets
are obtained by composing each action with the current EEF pose."""

from __future__ import annotations

import numpy as np

__all__ = [
    "rot_dim",
    "rot6d_to_matrix",
    "quat_xyzw_to_matrix",
    "axis_angle_to_matrix",
    "pose_xyzw_to_matrix",
    "matrix_to_quat_xyzw",
    "invert_transform",
    "decode_actions_to_world",
]


def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rot_dim(rotation_repr: str) -> int:
    """Number of rotation channels for a given representation."""
    return {"rot6d": 6, "quat_xyzw": 4, "axis_angle": 3}[rotation_repr]


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """6-D continuous rotation (first two basis columns + Gram-Schmidt) -> (..., 3, 3)."""
    rot6d = np.asarray(rot6d, dtype=np.float32)
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]
    b1 = _unit(a1)
    b2 = _unit(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Quaternion [qx, qy, qz, qw] -> rotation matrix (..., 3, 3)."""
    x, y, z, w = np.moveaxis(_unit(np.asarray(quat, dtype=np.float32)), -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty((*np.asarray(quat).shape[:-1], 3, 3), dtype=np.float32)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """Axis-angle (3-vector, magnitude=angle) -> rotation matrix (..., 3, 3)."""
    axis_angle = np.asarray(axis_angle, dtype=np.float32)
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    axis = axis_angle / np.maximum(angle, 1e-8)
    x, y, z = np.moveaxis(axis, -1, 0)
    ca = np.cos(angle[..., 0])
    sa = np.sin(angle[..., 0])
    omc = 1.0 - ca
    m = np.empty((*axis_angle.shape[:-1], 3, 3), dtype=np.float32)
    m[..., 0, 0] = ca + x * x * omc
    m[..., 0, 1] = x * y * omc - z * sa
    m[..., 0, 2] = x * z * omc + y * sa
    m[..., 1, 0] = y * x * omc + z * sa
    m[..., 1, 1] = ca + y * y * omc
    m[..., 1, 2] = y * z * omc - x * sa
    m[..., 2, 0] = z * x * omc - y * sa
    m[..., 2, 1] = z * y * omc + x * sa
    m[..., 2, 2] = ca + z * z * omc
    small = angle[..., 0] < 1e-8
    if np.any(small):
        m[small] = np.eye(3, dtype=np.float32)
    return m


def pose_xyzw_to_matrix(pose: np.ndarray) -> np.ndarray:
    """7-D pose [x, y, z, qx, qy, qz, qw] -> homogeneous transform (..., 4, 4)."""
    pose = np.asarray(pose, dtype=np.float32)
    m = np.broadcast_to(np.eye(4, dtype=np.float32), (*pose.shape[:-1], 4, 4)).copy()
    m[..., :3, 3] = pose[..., :3]
    m[..., :3, :3] = quat_xyzw_to_matrix(pose[..., 3:7])
    return m


def matrix_to_quat_xyzw(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix -> [qx, qy, qz, qw], canonicalised to qw >= 0."""
    matrix = np.asarray(matrix, dtype=np.float32)
    q = np.empty((*matrix.shape[:-2], 4), dtype=np.float32)
    trace = np.trace(matrix, axis1=-2, axis2=-1)
    for idx in np.ndindex(trace.shape):
        m = matrix[idx]
        tr = trace[idx]
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2.0
            q[idx] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        else:
            axis = int(np.argmax(np.diag(m)))
            if axis == 0:
                s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
                q[idx] = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
            elif axis == 1:
                s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
                q[idx] = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
            else:
                s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
                q[idx] = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = _unit(q)
    q = np.where(q[..., 3:4] < 0, -q, q)  # qw >= 0
    return q.astype(np.float32)


def _rel_rotation_to_matrix(rot: np.ndarray, rotation_repr: str) -> np.ndarray:
    if rotation_repr == "rot6d":
        return rot6d_to_matrix(rot)
    if rotation_repr == "quat_xyzw":
        return quat_xyzw_to_matrix(rot)
    if rotation_repr == "axis_angle":
        return axis_angle_to_matrix(rot)
    raise ValueError(f"Unsupported rotation_repr: {rotation_repr}")


def invert_transform(t: np.ndarray) -> np.ndarray:
    """Inverse of a homogeneous SE(3) transform (..., 4, 4)."""
    t = np.asarray(t, dtype=np.float32)
    inv = np.broadcast_to(np.eye(4, dtype=np.float32), t.shape).copy()
    r_t = np.swapaxes(t[..., :3, :3], -1, -2)
    inv[..., :3, :3] = r_t
    inv[..., :3, 3] = -np.einsum("...ij,...j->...i", r_t, t[..., :3, 3])
    return inv


def decode_actions_to_world(
    current_pose_xyzw: np.ndarray,
    actions: np.ndarray,
    rotation_repr: str = "rot6d",
    eef_extrinsic: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose relative actions with the current EEF pose.
    
    current_pose_xyzw is [x, y, z, qx, qy, qz, qw]; actions are [H, A].
    With extrinsic E, re-express actions as inv(E) @ relative @ E before
    composition. Return positions [H, 3], xyzw quaternions [H, 4], and
    absolute gripper commands [H] in their original units."""
    current = pose_xyzw_to_matrix(np.asarray(current_pose_xyzw, np.float32))  # (4,4)
    actions = np.asarray(actions, dtype=np.float32)
    rd = rot_dim(rotation_repr)
    n = actions.shape[0]
    rel = np.broadcast_to(np.eye(4, dtype=np.float32), (n, 4, 4)).copy()
    rel[:, :3, 3] = actions[:, 0:3]
    rel[:, :3, :3] = _rel_rotation_to_matrix(actions[:, 3:3 + rd], rotation_repr)
    if eef_extrinsic is not None:
        e = np.asarray(eef_extrinsic, dtype=np.float32).reshape(4, 4)
        e_inv = invert_transform(e)
        rel = np.einsum("ij,njk,kl->nil", e_inv, rel, e)  # rel' = E^-1 @ rel @ E
    world = np.einsum("ij,njk->nik", current, rel)
    return (
        world[:, :3, 3].astype(np.float32),
        matrix_to_quat_xyzw(world[:, :3, :3]),
        actions[:, 3 + rd].astype(np.float32),
    )


def matrix_to_rot6d(matrix):
    """Encode the first two rotation-matrix columns as a 6D rotation."""
    import numpy as _np
    m = _np.asarray(matrix, dtype=_np.float32)
    return _np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1).astype(_np.float32)


def encode_actions_from_world(current_pose_xyzw, target_pose_xyzw, gripper,
                              rotation_repr="rot6d", eef_extrinsic=None):
    """Encode absolute targets as rot6d actions relative to the current pose.
    
    The relative transform is inv(current) @ target. If extrinsic E was
    used during decoding, undo it as E @ relative @ inv(E). Gripper values
    are passed through in model units."""
    import numpy as _np
    if rotation_repr != "rot6d":
        raise ValueError("encode_actions_from_world currently supports rot6d only")
    cur = pose_xyzw_to_matrix(_np.asarray(current_pose_xyzw, _np.float32))          # (4,4)
    tgt = pose_xyzw_to_matrix(_np.asarray(target_pose_xyzw, _np.float32))           # (H,4,4)
    rel = _np.einsum("ij,njk->nik", invert_transform(cur), tgt)                     # inv(cur)@tgt
    if eef_extrinsic is not None:
        e = _np.asarray(eef_extrinsic, _np.float32).reshape(4, 4)
        e_inv = invert_transform(e)
        rel = _np.einsum("ij,njk,kl->nil", e, rel, e_inv)                          # undo E^-1 rel E
    n = rel.shape[0]
    out = _np.zeros((n, 3 + 6 + 1), dtype=_np.float32)
    out[:, 0:3] = rel[:, :3, 3]
    out[:, 3:9] = matrix_to_rot6d(rel[:, :3, :3])
    out[:, 9] = _np.asarray(gripper, _np.float32).reshape(n)
    return out
