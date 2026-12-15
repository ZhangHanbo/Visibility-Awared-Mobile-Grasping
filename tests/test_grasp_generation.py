import base64
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
import requests
from PIL import Image

from grasp_anywhere.grasping_client.config import GraspingConfig, GraspingMode
from grasp_anywhere.grasping_client.grasp_generation import predict_grasps


def _response(monkeypatch, poses=(), scores=()):
    post = Mock()
    post.return_value.json.return_value = {
        "pred_grasps_cam": np.asarray(poses).tolist(),
        "scores": list(scores),
        "contact_pts": [],
    }
    monkeypatch.setattr(requests, "post", post)
    return post


def _decode(png):
    with Image.open(BytesIO(base64.b64decode(png))) as image:
        return np.asarray(image)


def _contact_config(mode=GraspingMode.DEPTH_SEGMENTATION):
    config = GraspingConfig.from_services(
        {
            "contactdiffusion_url": "http://contact:4004",
            "graspnet_url": "http://graspnet:4003",
        }
    )
    config.mode = mode
    return config


def test_legacy_depth_contract(monkeypatch):
    grasp = np.eye(4)
    other = grasp.copy()
    other[0, 3] = 0.1
    post = _response(monkeypatch, [grasp, other], [0.15, 0.7])
    config = GraspingConfig.from_services({"graspnet_url": "http://graspnet:4003"})
    poses, scores = predict_grasps(
        config,
        rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        depth=np.ones((2, 2)),
        segmap=np.ones((2, 2), dtype=np.uint8),
        K=np.eye(3),
        base_from_camera=np.eye(4),
    )

    assert GraspingConfig.from_services({}).url == "http://localhost:4003"
    assert post.call_args.args == ("http://graspnet:4003/sample_grasp",)
    assert post.call_args.kwargs["timeout"] == 30
    assert set(post.call_args.kwargs["json"]) == {
        "image_rgb",
        "image_depth",
        "segmap",
        "K",
        "segmap_id",
    }
    np.testing.assert_array_equal(poses, [other, grasp])
    np.testing.assert_array_equal(scores, [0.7, 0.15])


def test_contact_depth_request_preserves_mask_and_calibration(monkeypatch):
    post = _response(monkeypatch)
    depth = np.array([[1.25, 0.0, -0.5], [np.nan, 0.5, 100.0]])
    mask = np.array([[1, 0, 1], [1, 2, 1]], dtype=np.uint8)
    intrinsics = np.array([[250.0, 0.0, 1.5], [0.0, 250.0, 1.0], [0.0, 0.0, 1.0]])
    base_from_camera = np.eye(4)
    base_from_camera[:3, 3] = [0.1, 0.2, 1.2]
    poses, scores = predict_grasps(
        _contact_config(),
        rgb=np.zeros((*depth.shape, 3), dtype=np.uint8),
        depth=depth,
        segmap=mask,
        K=intrinsics,
        base_from_camera=base_from_camera,
    )

    assert post.call_args.args == ("http://contact:4004/sample_grasp",)
    payload = post.call_args.kwargs["json"]
    np.testing.assert_array_equal(_decode(payload["image_depth"]), [[1250, 0, 0], [0, 500, 0]])
    np.testing.assert_array_equal(_decode(payload["segmap"]), mask)
    np.testing.assert_array_equal(payload["K"], intrinsics.ravel())
    np.testing.assert_array_equal(payload["base_from_camera"], base_from_camera)
    assert payload["segmap_id"] == 1
    assert poses.shape == (0, 4, 4)
    assert scores.shape == (0,)


def test_contact_point_cloud_keeps_server_tie_order(monkeypatch):
    grasps = np.repeat(np.eye(4)[None], 3, axis=0)
    grasps[:, 0, 3] = [0.1, 0.2, 0.3]
    post = _response(monkeypatch, grasps, [0.05, 0.2, 0.2])
    target = np.array([[0.1, 0.0, 0.8]])
    full = np.vstack((target, [[0.2, 0.1, 0.75]]))
    poses, scores = predict_grasps(
        _contact_config(GraspingMode.POINTCLOUD_SEGMENTATION),
        full_pc=full,
        segment_pc=target,
        base_from_camera=np.eye(4),
    )

    assert post.call_args.args == ("http://contact:4004/sample_grasp_with_context",)
    payload = post.call_args.kwargs["json"]
    np.testing.assert_array_equal(payload["full_pc"], full)
    np.testing.assert_array_equal(payload["segment_pc"], target)
    np.testing.assert_array_equal(poses, grasps[[1, 2, 0]])
    np.testing.assert_array_equal(scores, [0.2, 0.2, 0.05])


def test_contact_zoom_round_trips_pose_and_base_calibration(monkeypatch):
    zoomed_pose = np.eye(4)
    zoomed_pose[2, 3] = 0.4
    post = _response(monkeypatch, [zoomed_pose], [0.0])
    target = np.array([[-0.02, 0.0, 0.8], [0.02, 0.0, 0.8]])
    scene = np.vstack((target, [[0.0, 0.1, 0.9], [0.0, 2.0, 0.8]]))
    base_from_camera = np.array(
        [[1, 0, 0, 0.1], [0, 0, -1, 0.2], [0, 1, 0, 1.2], [0, 0, 0, 1]]
    )
    poses, scores = predict_grasps(
        _contact_config(GraspingMode.POINTCLOUD_ZOOM_SEGMENTATION),
        full_pc=scene,
        segment_pc=target,
        base_from_camera=base_from_camera,
    )

    payload = post.call_args.kwargs["json"]
    np.testing.assert_allclose(np.asarray(payload["segment_pc"])[:, 2], 0.4)
    assert len(payload["full_pc"]) == 3
    np.testing.assert_allclose(poses[0, :3, 3], [0.0, 0.0, 0.8])
    np.testing.assert_allclose(
        np.asarray(payload["base_from_camera"]) @ zoomed_pose,
        base_from_camera @ poses[0],
    )
    np.testing.assert_array_equal(scores, [0.0])


def test_contact_transport_errors_propagate(monkeypatch):
    post = _response(monkeypatch)
    post.return_value.raise_for_status.side_effect = requests.HTTPError("500")
    config = _contact_config(GraspingMode.POINTCLOUD_SEGMENTATION)
    with pytest.raises(requests.HTTPError, match="500"):
        predict_grasps(
            config,
            full_pc=np.zeros((1, 3)),
            segment_pc=np.zeros((1, 3)),
            base_from_camera=np.eye(4),
        )


def test_contact_requires_camera_calibration(monkeypatch):
    post = _response(monkeypatch)
    with pytest.raises(ValueError, match="base_from_camera"):
        predict_grasps(
            _contact_config(GraspingMode.POINTCLOUD_SEGMENTATION),
            full_pc=np.zeros((1, 3)),
            segment_pc=np.zeros((1, 3)),
        )
    post.assert_not_called()
