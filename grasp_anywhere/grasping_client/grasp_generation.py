import base64
from io import BytesIO
from typing import Optional

import numpy as np
import requests
from PIL import Image

from grasp_anywhere.grasping_client.config import GraspingConfig, GraspingMode
from grasp_anywhere.utils.logger import log
from grasp_anywhere.utils.pointcloud_transfer import (
    crop_point_cloud,
    densify_point_cloud,
    get_zoom_transform,
    transfer_grasps_back,
    transfer_point_cloud,
)


def _convert_pil_image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def _request_grasps(config, endpoint, payload, base_from_camera):
    if config.uses_contactdiffusion:
        payload["base_from_camera"] = base_from_camera.tolist()

    url = f"{config.url.rstrip('/')}/{endpoint}"
    response = requests.post(url, json=payload, timeout=config.timeout)
    response.raise_for_status()
    result = response.json()
    pred_grasps_cam = np.array(result["pred_grasps_cam"]).reshape(-1, 4, 4)
    scores = np.array(result["scores"])

    if config.uses_contactdiffusion:
        if scores.shape != (len(pred_grasps_cam),):
            raise ValueError("ContactDiffusion returned misaligned grasps and scores")
        # Keep the geometric ranker's tie order and retain zero-score candidates.
        sorted_indices = np.argsort(-scores, kind="stable")
    else:
        sorted_indices = np.argsort(scores)[::-1]
    return pred_grasps_cam[sorted_indices], scores[sorted_indices]


def _predict_grasps_depth_segmentation(
    config: GraspingConfig, image_rgb, image_depth, segmap, K, base_from_camera
):
    """
    Sends RGB, Depth, Segmap, and Intrinsics to the server and gets grasp predictions.
    Internal function.
    """
    if image_rgb is None or image_depth is None or segmap is None or K is None:
        raise ValueError(
            "Missing required arguments for DEPTH_SEGMENTATION mode: rgb, depth, segmap, K"
        )

    segmap_id = 1
    max_depth_m = np.iinfo(np.uint16).max / config.depth_image_scaling
    valid_depth = (
        np.isfinite(image_depth) & (image_depth > 0) & (image_depth <= max_depth_m)
    )
    image_depth_mm = (
        np.where(valid_depth, image_depth, 0) * config.depth_image_scaling
    ).astype(np.uint16)

    image_rgb_pil = Image.fromarray(image_rgb)
    image_depth_pil = Image.fromarray(image_depth_mm)
    segmap_pil = Image.fromarray(segmap)

    payload = {
        "image_rgb": _convert_pil_image_to_base64(image_rgb_pil),
        "image_depth": _convert_pil_image_to_base64(image_depth_pil),
        "segmap": _convert_pil_image_to_base64(segmap_pil),
        "K": K.flatten().tolist() if isinstance(K, np.ndarray) else K,
        "segmap_id": segmap_id,
    }

    backend = "ContactDiffusion" if config.uses_contactdiffusion else "GraspNet"
    log.info("Sending depth grasp request to %s", backend)
    return _request_grasps(config, "sample_grasp", payload, base_from_camera)


def _predict_grasps_pointcloud_segmentation(
    config: GraspingConfig, full_pc, segment_pc, base_from_camera
):
    """
    Sends Full Pointcloud and Segment Pointcloud to the server and gets grasp predictions.
    Internal function.
    """
    if full_pc is None or segment_pc is None:
        raise ValueError(
            "Missing required arguments for POINTCLOUD_SEGMENTATION mode: full_pc, segment_pc"
        )

    payload = {
        "full_pc": full_pc.tolist(),
        "segment_pc": segment_pc.tolist(),
    }

    return _request_grasps(
        config, "sample_grasp_with_context", payload, base_from_camera
    )


def _predict_grasps_pointcloud_zoom_segmentation(
    config: GraspingConfig, full_pc, segment_pc, visualize, base_from_camera
):
    """
    Zooms into the object, calls the pointcloud interface, and transforms grasps back.
    Internal function.
    """
    if full_pc is None or segment_pc is None:
        raise ValueError(
            "Missing required arguments for POINTCLOUD_ZOOM_SEGMENTATION mode: full_pc, segment_pc"
        )

    if config.uses_contactdiffusion and len(segment_pc) == 0:
        return _predict_grasps_pointcloud_segmentation(
            config, full_pc, segment_pc, base_from_camera
        )

    # 1. Zoom logic
    obj_center_cam = np.mean(segment_pc, axis=0)
    T_zoom = get_zoom_transform(obj_center_cam, target_distance=config.target_zoom_dist)

    full_pcd_best = transfer_point_cloud(full_pc, T_zoom)
    segment_pcd_best = transfer_point_cloud(segment_pc, T_zoom)

    # 2. Crop and Densify
    obj_center_best = np.mean(segment_pcd_best, axis=0)

    full_pcd_best = crop_point_cloud(
        full_pcd_best, obj_center_best, radius=config.zoom_radius
    )
    segment_pcd_best = densify_point_cloud(segment_pcd_best)

    # Preserve the calibrated base geometry after moving points to the zoomed frame.
    if config.uses_contactdiffusion:
        base_from_camera = base_from_camera @ np.linalg.inv(T_zoom)
    pred_grasps_best, scores = _predict_grasps_pointcloud_segmentation(
        config, full_pcd_best, segment_pcd_best, base_from_camera
    )

    if not config.uses_contactdiffusion:
        valid_idxs = scores >= config.score_threshold
        pred_grasps_best = pred_grasps_best[valid_idxs]
        scores = scores[valid_idxs]

    # Visualize Zoomed View if requested
    if visualize:
        from grasp_anywhere.utils.visualization_utils import visualize_grasps_pcd

        visualize_grasps_pcd(
            pred_grasps_best,
            scores,
            segment_pcd_best,
            window_name="Zoomed Pointcloud & Grasps",
        )

    # 4. Convert back to original camera frame
    pred_grasps_cam = transfer_grasps_back(pred_grasps_best, T_zoom)

    return pred_grasps_cam, scores


def predict_grasps(
    config: GraspingConfig,
    rgb: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
    segmap: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    full_pc: Optional[np.ndarray] = None,
    segment_pc: Optional[np.ndarray] = None,
    visualize: bool = False,
    base_from_camera: Optional[np.ndarray] = None,
):
    """
    Unified entry point for grasp prediction.
    Dispatches to the appropriate implementation based on config.mode.

    Args:
        config: GraspingConfig object containing 'mode' and parameters.
        rgb: (H, W, 3) Image, required for DEPTH_SEGMENTATION.
        depth: (H, W) Image, required for DEPTH_SEGMENTATION.
        segmap: (H, W) Image, required for DEPTH_SEGMENTATION.
        K: (3, 3) Intrinsics, required for DEPTH_SEGMENTATION.
        full_pc: (N, 3) Point Cloud, required for POINTCLOUD variants.
        segment_pc: (M, 3) Point Cloud, required for POINTCLOUD variants.
        visualize: Boolean, enables debug visualization for supported modes.
        base_from_camera: (4, 4) Camera optical to robot base transform in meters.
            Required by ContactDiffusion for all modes.

    Returns:
        pred_grasps_cam: (K, 4, 4) Grasps in camera frame.
        scores: (K,) Scores for each grasp.
    """
    # No fallback: a failed service call (network error / HTTP 500) MUST raise, not silently
    # return None -- which the scheduler would report as PERCEPTION_FAILURE, hiding the real
    # error. Only a genuine empty prediction (200 OK with 0 grasps) returns empty arrays, which
    # is the sole legitimate PERCEPTION_FAILURE.
    if config.uses_contactdiffusion:
        base_from_camera = np.asarray(base_from_camera, dtype=float)
        if base_from_camera.shape != (4, 4) or not np.isfinite(base_from_camera).all():
            raise ValueError(
                "ContactDiffusion requires a finite 4×4 base_from_camera transform"
            )

    if config.mode == GraspingMode.DEPTH_SEGMENTATION:
        return _predict_grasps_depth_segmentation(
            config, rgb, depth, segmap, K, base_from_camera
        )

    elif config.mode == GraspingMode.POINTCLOUD_SEGMENTATION:
        return _predict_grasps_pointcloud_segmentation(
            config, full_pc, segment_pc, base_from_camera
        )

    elif config.mode == GraspingMode.POINTCLOUD_ZOOM_SEGMENTATION:
        return _predict_grasps_pointcloud_zoom_segmentation(
            config, full_pc, segment_pc, visualize, base_from_camera
        )

    else:
        raise ValueError(f"Unknown grasping mode: {config.mode}")
