from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.grasp_demo.simulator import Simulator
from grasp_anywhere.benchmark.maniskill_task import initialize_live_depth, run_grasp_trial


def test_planner_success_is_separate_from_the_monitored_hold():
    env = Mock()
    env.benchmark_manager.enabled = False
    env.get_hold_monitoring_results.return_value = (False, True, False, [])
    scheduler = Mock()
    scheduler.grasp_anywhere.return_value = (True, "Planner reached its grasp pose")

    result, trajectory = run_grasp_trial(
        env,
        scheduler,
        {"monitor": {"hold_seconds": 2.0, "post_grasp_wait_s": 0}},
        0,
        "test_model",
        [1, 2, 3],
        "unique_actor",
        max_attempts=3,
    )

    np.testing.assert_array_equal(scheduler.grasp_anywhere.call_args.args[0], [[1, 2, 3]])
    assert scheduler.grasp_anywhere.call_args.kwargs == {
        "max_attempts": 3,
        "target_model_id": "unique_actor",
    }
    env.start_monitoring.assert_called_once_with(
        "unique_actor", hold_seconds=2.0, contact_force_threshold=0.001
    )
    env.arm_hold_monitoring.assert_called_once()
    env.stop_monitoring.assert_called_once()
    assert result["planner_success"]
    assert not result["success"]
    assert result["failure_reason"] == "grasping_failure"
    assert trajectory is None


def test_trial_error_stops_monitoring_and_recording():
    env = Mock()
    scheduler = Mock()
    scheduler.grasp_anywhere.side_effect = RuntimeError("detector unavailable")
    with pytest.raises(RuntimeError, match="detector unavailable"):
        run_grasp_trial(
            env, scheduler, {}, 0, "test_model", [1, 2, 3], "unique_actor",
            record_trajectory=True,
        )
    env.stop_monitoring.assert_called_once()
    env.stop_trajectory_recording.assert_called_once()
    env.arm_hold_monitoring.assert_not_called()


@pytest.mark.parametrize("minimum_observed, success", [(0.09, False), (0.11, True)])
def test_lift_scoring_requires_clearance_through_the_hold(monkeypatch, minimum_observed, success):
    from grasp_anywhere.benchmark import maniskill_task

    env = Mock()
    env.benchmark_manager.enabled = False
    env.get_hold_monitoring_results.return_value = (False, True, True, [])
    scheduler = Mock()
    scheduler.grasp_anywhere.return_value = (True, "Grasp complete")
    actor = object()
    observe = Mock(return_value=(minimum_observed, 3.13))
    monkeypatch.setattr(maniskill_task, "_observe_lift_during_hold", observe)

    result, _ = run_grasp_trial(
        env, scheduler, {"monitor": {"hold_seconds": 2.0}}, 0, "test_model", [1, 2, 3],
        "unique_actor", minimum_lift_m=0.10, target_actor=actor, starting_z=3.0,
    )

    observe.assert_called_once_with(env, actor, 3.0, 2.2)
    env.arm_hold_monitoring.assert_called_once()
    assert result["hold_success"]
    assert result["success"] is success
    assert result["lift_success"] is success
    assert result["lift_height_m"] == pytest.approx(0.13)
    assert result["failure_reason"] == (None if success else "grasping_failure")


def test_live_depth_initializes_map_from_synchronized_camera_joints():
    env = Mock()
    env.get_sensor_snapshot.return_value = {
        "depth": np.zeros((2, 3)),
        "intrinsics": np.eye(3),
        "joint_states": (["pan", "tilt"], [0.1, 0.2]),
    }
    robot = Mock()

    initialize_live_depth(env, robot)

    joints = {"pan": 0.1, "tilt": 0.2}
    robot.compute_camera_pose_from_joints.assert_called_once_with(joints)
    robot.scene.update.assert_called_once_with(
        env.get_sensor_snapshot.return_value["depth"],
        env.get_sensor_snapshot.return_value["intrinsics"],
        robot.compute_camera_pose_from_joints.return_value, joints,
    )


def test_preview_capture_aligns_rgb_depth_and_segmentation():
    camera = Mock()
    camera.get_obs.return_value = {
        "rgb": np.zeros((1, 2, 3, 3), dtype=np.uint8),
        "depth": np.array([[[[1000], [0], [1500]], [[1000], [0], [2000]]]]),
        "segmentation": np.array([[[[3], [0], [4]], [[3], [0], [4]]]]),
    }
    camera_from_world = np.eye(4)
    camera_from_world[2, 3] = -1
    camera.get_params.return_value = {
        "intrinsic_cv": np.eye(3)[None],
        "extrinsic_cv": camera_from_world[None],
    }
    scene = SimpleNamespace(
        human_render_cameras={"render_camera": camera}, update_render=Mock()
    )
    simulator = Simulator()
    simulator._env = SimpleNamespace(
        _env_lock=RLock(),
        env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)),
        raise_if_background_failed=Mock(),
    )
    simulator._actors = [SimpleNamespace(per_scene_id=np.array([3]))]
    simulator._task_id = 0

    preview = simulator._capture(preview=True)

    scene.update_render.assert_called_once()
    camera.capture.assert_called_once()
    camera.get_obs.assert_called_once_with(depth=True, position=False, segmentation=True)
    assert preview.rgb.shape == (2, 3, 3)
    np.testing.assert_array_equal(preview.rgb[0, 0], [81, 223, 170])
    np.testing.assert_allclose(preview.depth_m, [[1, 0, 1.5], [1, 0, 2]])
    np.testing.assert_array_equal(preview.instance_ids, [[3, 0, 4], [3, 0, 4]])
    np.testing.assert_array_equal(preview.world_from_camera, np.linalg.inv(camera_from_world))
