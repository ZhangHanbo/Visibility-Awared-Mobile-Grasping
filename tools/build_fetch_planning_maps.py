#!/usr/bin/env python3
"""Build kinematic planning maps from deterministic Fetch joint samples.

Run from the repository root in the Linux planning environment, after building
IKFast. These sampled estimates use the repository's Fetch kinematics and
support the interactive demo. The planner still checks IK and collision at
runtime.
"""

from __future__ import annotations

import argparse
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_anywhere.robot import kinematics


CAPABILITY_POSITION_STEP = 0.025
CAPABILITY_ANGLE_STEP = 0.15
REACHABILITY_STEP = 0.05
REACHABILITY_ORIGIN = np.zeros(3, dtype=np.float32)
TORSO_POSITION_STEP = 0.02
TORSO_LIFT_STEP = 0.05

ARM_CHAIN = (
    (kinematics.SHOULDER_PAN_OFFSET, 2),
    (kinematics.SHOULDER_LIFT_OFFSET, 1),
    (kinematics.UPPERARM_ROLL_OFFSET, 0),
    (kinematics.ELBOW_FLEX_OFFSET, 1),
    (kinematics.FOREARM_ROLL_OFFSET, 0),
    (kinematics.WRIST_FLEX_OFFSET, 1),
    (kinematics.WRIST_ROLL_OFFSET, 0),
)


def gripper_kinematics(q):
    """Return base-frame gripper poses and Yoshikawa manipulability."""
    basis = np.eye(3)
    rotations = np.tile(basis, (len(q), 1, 1))
    position = np.tile(kinematics.TORSO_BASE_OFFSET, (len(q), 1))
    position[:, 2] += q[:, 0]
    axes = np.empty((len(q), 8, 3))
    axes[:, 0] = basis[2]
    origins = np.empty_like(axes)
    origins[:, 0] = position

    for joint, (offset, axis) in enumerate(ARM_CHAIN, start=1):
        position += rotations @ offset
        origins[:, joint] = position
        axes[:, joint] = rotations[:, :, axis]
        rotations = rotations @ Rotation.from_rotvec(q[:, joint, None] * basis[axis]).as_matrix()
    position += rotations @ kinematics.GRIPPER_OFFSET

    # Every revolute joint contributes an axis cross lever arm to linear
    # velocity, and its base-frame axis to angular velocity. The prismatic
    # torso contributes only a linear velocity along Z.
    linear = np.cross(axes, position[:, None, :] - origins)
    linear[:, 0] = axes[:, 0]
    axes[:, 0] = 0
    jacobian_t = np.concatenate((linear, axes), axis=2)
    determinant = np.linalg.det(jacobian_t.transpose(0, 2, 1) @ jacobian_t)
    return position, rotations, np.sqrt(np.maximum(determinant, 0.0))


def _check_ikfast(lower, upper, compute_fk):
    q = np.random.default_rng(2026).uniform(lower, upper, size=(32, 8))
    xyz, rotation, _ = gripper_kinematics(q)
    for joints, point, matrix in zip(q, xyz, rotation):
        ref_point, ref_matrix = compute_fk(joints.tolist())
        np.testing.assert_allclose(point, ref_point, atol=1e-5, rtol=0)
        np.testing.assert_allclose(matrix, ref_matrix, atol=1e-5, rtol=0)


def _pack_bins(bins):
    # Six signed 8-bit coordinates fit in the lower 48 bits. All supported
    # Fetch poses lie within these bounds at the resolutions above.
    if bins.min() < -128 or bins.max() > 127:
        raise ValueError("Fetch voxel index outside expected kinematic bounds")
    key = np.zeros(len(bins), dtype=np.int64)
    for column in bins.T:
        key = (key << 8) | (column + 128)
    return key


def _unpack_bins(keys, width):
    shifts = 8 * np.arange(width - 1, -1, -1, dtype=np.int64)
    return (((keys[:, None] >> shifts) & 255) - 128).astype(np.int32)


def _best_samples(keys, scores):
    # Primary order is the voxel key, then descending score within that voxel.
    order = np.lexsort((-scores, keys))
    ordered_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(ordered_keys[1:] != ordered_keys[:-1]) + 1]
    return order[starts], np.diff(np.r_[starts, len(scores)])


def build_maps(n_samples, batch, seed, lower, upper):
    rng = np.random.default_rng(seed)
    samples = np.empty((n_samples, 7), dtype=np.float32)
    capability_keys = np.empty(n_samples, dtype=np.int64)
    reachability_keys = np.empty(n_samples, dtype=np.int64)
    torso_keys = np.empty(n_samples, dtype=np.int32)
    accepted = 0

    for start in range(0, n_samples, batch):
        stop = min(n_samples, start + batch)
        q = rng.uniform(lower, upper, size=(stop - start, 8))
        xyz, rotations, scores = gripper_kinematics(q)
        keep = xyz[:, 2] >= 0
        xyz, rotations, scores = xyz[keep], rotations[keep], scores[keep]
        if not len(xyz):
            continue
        section = slice(accepted, accepted + len(xyz))
        accepted += len(xyz)
        euler = Rotation.from_matrix(rotations).as_euler("xyz")
        samples[section, :3] = xyz
        samples[section, 3:6] = euler
        samples[section, 6] = scores

        cap_bins = np.rint(
            np.column_stack((xyz / CAPABILITY_POSITION_STEP, euler / CAPABILITY_ANGLE_STEP))
        ).astype(np.int32)
        capability_keys[section] = _pack_bins(cap_bins)
        reach_bins = np.floor(
            (samples[section, :3] - REACHABILITY_ORIGIN) / REACHABILITY_STEP
        ).astype(np.int32)
        reachability_keys[section] = _pack_bins(reach_bins)
        torso_xyz = np.rint(xyz / TORSO_POSITION_STEP).astype(np.int32)
        torso_lift = np.rint(q[keep, 0] / TORSO_LIFT_STEP).astype(np.int32)
        torso_keys[section] = _pack_bins(torso_xyz) * 16 + torso_lift
        if stop == n_samples or (start // batch + 1) % 10 == 0:
            print(f"Computed forward kinematics for {stop:,}/{n_samples:,} samples", flush=True)

    if not accepted:
        raise ValueError("No sampled gripper positions were on or above the ground")
    print(f"Kept {accepted:,} poses on or above the ground", flush=True)
    samples = samples[:accepted]
    capability_keys = capability_keys[:accepted]
    reachability_keys = reachability_keys[:accepted]
    torso_keys = torso_keys[:accepted]

    cap_best, counts = _best_samples(capability_keys, samples[:, 6])
    capability = np.column_stack(
        (samples[cap_best, :6], counts.astype(np.float32), samples[cap_best, 6])
    )

    reach_best, _ = _best_samples(reachability_keys, samples[:, 6])
    reachability = {
        "origin": REACHABILITY_ORIGIN.copy(),
        "voxel_size": REACHABILITY_STEP,
        "voxels_ijk": _unpack_bins(reachability_keys[reach_best], 3),
        "scores": samples[reach_best, 6],
    }

    torso_4d, torso_counts = np.unique(torso_keys, return_counts=True)
    torso_xyz = torso_4d // 16
    torso_best, _ = _best_samples(torso_xyz, torso_counts)
    torso_ijk = _unpack_bins(torso_xyz[torso_best], 3)
    best_torso = np.clip(
        (torso_4d[torso_best] % 16) * TORSO_LIFT_STEP, lower[0], upper[0]
    ).astype(np.float32)
    torso = {
        "xyz_step": TORSO_POSITION_STEP,
        "torso_step": TORSO_LIFT_STEP,
        "xyz_ijk": torso_ijk,
        "xyz": torso_ijk.astype(np.float32) * TORSO_POSITION_STEP,
        "best_torso": best_torso,
        "best_count": torso_counts[torso_best],
        "n_samples": n_samples,
        "n_above_ground": accepted,
        "seed": seed,
    }
    return capability, reachability, torso


def _write_map(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=3_000_000)
    parser.add_argument("--batch", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.n_samples <= 0 or args.batch <= 0 or args.seed < 0:
        parser.error("Sample count and batch must be positive and seed must be nonnegative")

    from grasp_anywhere.robot.ik.ikfast_api import (
        JOINT_LIMITS_LOWER,
        JOINT_LIMITS_UPPER,
        compute_fk,
    )

    _check_ikfast(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER, compute_fk)
    capability, reachability, torso = build_maps(
        args.n_samples, args.batch, args.seed, JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data, count in (
        ("capability_map.pkl", capability, len(capability)),
        ("reachability_map.pkl", reachability, len(reachability["scores"])),
        ("torso_map.pkl", torso, len(torso["best_torso"])),
    ):
        path = args.out_dir / name
        _write_map(path, data)
        print(f"Wrote {count:,} entries to {path}", flush=True)


if __name__ == "__main__":
    main()
