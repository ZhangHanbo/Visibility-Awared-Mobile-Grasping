"""Place a target on an observed, upward-facing surface in the simulator."""

import numpy as np


_NEIGHBOR_RADIUS_PX = 6
_MIN_SURFACE_POINTS = 6
_MAX_PLANE_RESIDUAL_M = 0.003
_MIN_NORMAL_Z = np.cos(np.deg2rad(30))
_CLEARANCE_M = 0.005


class PlacementError(ValueError):
    """A clicked surface cannot support the selected target placement."""


def _backproject(rows, cols, depth_m, intrinsics, world_from_camera):
    pixels = np.column_stack((cols, rows, np.ones_like(rows)))
    rays = np.linalg.solve(intrinsics, pixels.T).T
    camera_points = rays * depth_m[:, None]
    return camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def _support_plane(depth, instances, intrinsics, world_from_camera, row, col):
    radius = _NEIGHBOR_RADIUS_PX
    height, width = depth.shape
    top, bottom = max(0, row - radius), min(height, row + radius + 1)
    left, right = max(0, col - radius), min(width, col + radius + 1)
    nearby_depth = depth[top:bottom, left:right]
    nearby_instances = instances[top:bottom, left:right]
    click_depth = depth[row, col]

    # Keep depths in the clicked region and exclude jumps across nearby edges.
    pixel_spacing = click_depth / min(intrinsics[0, 0], intrinsics[1, 1])
    max_jump = max(0.010, 4 * radius * pixel_spacing)
    valid = (
        (nearby_instances == instances[row, col])
        & np.isfinite(nearby_depth)
        & (nearby_depth > 0)
        & (np.abs(nearby_depth - click_depth) <= max_jump)
    )
    if np.count_nonzero(valid) < _MIN_SURFACE_POINTS:
        raise PlacementError("Choose a surface with more visible area around the click.")

    rows, cols = np.nonzero(valid)
    points = _backproject(
        rows + top, cols + left, nearby_depth[valid], intrinsics, world_from_camera
    )
    click_point = _backproject(
        np.array([row]), np.array([col]), np.array([click_depth]), intrinsics, world_from_camera
    )[0]
    center = points.mean(axis=0)
    centered = points - center
    _, spread, axes = np.linalg.svd(centered, full_matrices=False)
    if spread[1] <= max(1e-6, 0.05 * spread[0]):
        raise PlacementError("The clicked surface is too narrow to estimate its slope.")

    normal = axes[-1]
    if normal[2] < 0:
        normal = -normal
    residuals = np.abs(centered @ normal)
    if (
        np.quantile(residuals, 0.8) > _MAX_PLANE_RESIDUAL_M
        or abs((click_point - center) @ normal) > _MAX_PLANE_RESIDUAL_M
    ):
        raise PlacementError("Choose a flat surface away from edges.")
    if normal[2] < _MIN_NORMAL_Z - 1e-10:
        raise PlacementError("Choose a support surface sloped no more than 30 degrees.")
    return click_point, center, normal


def resolve_placement(
    depth_m,
    instance_ids,
    intrinsics,
    world_from_camera,
    click,
    collision_vertices_local,
    target_rotation_world,
    *,
    blocked_instance_ids=(),
    occupied_bounds=(),
):
    """Return the target origin in world XYZ meters for a normalized image click.

    Depth is positive optical Z in meters. ``instance_ids`` is the pixel-aligned
    actor-ID image with zero for background. ``click`` is (x, y) in [0, 1] from
    the image's upper-left. Supply collision vertices or all eight corners of
    the actor's local collision bounds, plus its intended world rotation.
    ``occupied_bounds`` contains world (min_xyz, max_xyz) bounds for other actors.
    """
    depth = np.asarray(depth_m, dtype=float)
    instances = np.asarray(instance_ids)
    intrinsic = np.asarray(intrinsics, dtype=float)
    world_from_camera = np.asarray(world_from_camera, dtype=float)
    click = np.asarray(click, dtype=float)
    vertices = np.asarray(collision_vertices_local, dtype=float)
    rotation = np.asarray(target_rotation_world, dtype=float)

    if depth.ndim != 2 or not depth.size or instances.shape != depth.shape:
        raise PlacementError("Placement requires aligned depth and instance images.")
    if click.shape != (2,) or not np.isfinite(click).all() or np.any((click < 0) | (click > 1)):
        raise PlacementError("Click inside the scene view to place the target.")
    if (
        intrinsic.shape != (3, 3)
        or not np.isfinite(intrinsic).all()
        or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
        or not np.allclose(intrinsic[2], (0, 0, 1))
        or not np.isclose(intrinsic[1, 0], 0)
        or world_from_camera.shape != (4, 4)
        or not np.isfinite(world_from_camera).all()
        or not np.allclose(world_from_camera[3], (0, 0, 0, 1))
    ):
        raise PlacementError("The scene view is missing valid camera calibration.")
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
        or rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
    ):
        raise PlacementError("The target is missing collision geometry or orientation.")

    height, width = depth.shape
    row = min(int(click[1] * height), height - 1)
    col = min(int(click[0] * width), width - 1)
    instance_id = instances[row, col]
    if not np.isfinite(depth[row, col]) or depth[row, col] <= 0 or instance_id <= 0:
        raise PlacementError("Choose a visible support surface.")
    if not np.isfinite(instance_id) or instance_id != int(instance_id):
        raise PlacementError("The clicked surface is missing an instance ID.")
    if int(instance_id) in blocked_instance_ids:
        raise PlacementError("Choose a support surface away from movable objects and the robot.")

    click_point, surface_center, normal = _support_plane(
        depth, instances, intrinsic, world_from_camera, row, col
    )
    rotated = vertices @ rotation.T
    position = click_point.copy()
    # Shift the lowest collision vertex above the tilted support plane without
    # changing the clicked X and Y coordinates or the target orientation.
    offset = (surface_center - click_point) @ normal - np.min(rotated @ normal)
    position[2] += offset / normal[2] + _CLEARANCE_M

    target_min = position + rotated.min(axis=0)
    target_max = position + rotated.max(axis=0)
    for bounds in occupied_bounds:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise PlacementError("An occupied object is missing valid collision bounds.")
        other_min, other_max = bounds
        if np.all(target_min < other_max) and np.all(other_min < target_max):
            raise PlacementError("The target would overlap another object or the robot.")
    return position
