"""Regression checks for local plan execution and RGB-D geometry."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import numpy as np
import pytest

from demo.interactive.local.simulator import LocalSimulator, _points_in_world


class _Controller:
    def __init__(self):
        self._env_lock = Lock()
        self.started = Event()
        self.at_last_waypoint = Event()
        self.paths = None
        self.stop_count = 0
        self.stop_monitor_count = 0

    def start_whole_body_motion(self, arm_path, base_path):
        self.paths = arm_path, base_path
        self.started.set()
        return True

    def start_joint_trajectory_async(self, trajectory_points, duration):
        self.started.set()
        return True

    def stop_all_motion(self):
        self.stop_count += 1

    def stop_whole_body_motion(self):
        self.stop_all_motion()

    def is_motion_done(self):
        return self.at_last_waypoint.is_set()

    def raise_if_background_failed(self):
        pass

    def stop_monitoring(self):
        self.stop_monitor_count += 1

    def arm_hold_monitoring(self):
        pass


def _simulator(monkeypatch):
    controller = _Controller()
    simulator = LocalSimulator()
    simulator._scene_data = {}
    simulator._env = controller
    state = {
        "scene_id": "scene1", "task_id": 0, "target_actor": "ycb_target",
        "target_xyz": [0.2, 0.4, 0.5], "base_config": [0.0, 0.0, 0.0],
        "arm_joints": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    monkeypatch.setattr(simulator, "motion_snapshot", state.copy)
    return simulator, controller, state


def test_rejects_stale_and_misaligned_plans_without_moving(monkeypatch):
    simulator, controller, state = _simulator(monkeypatch)
    base, arm = state["base_config"], state["arm_joints"]
    with pytest.raises(ValueError, match="moved after planning"):
        simulator.execute_plan([base], [arm], expected_state={**state, "target_xyz": [0, 0, 0]})
    with pytest.raises(ValueError, match="first waypoint"):
        simulator.execute_plan([[0.4, 0, 0]], [arm], expected_state=state)
    with pytest.raises(ValueError, match="finite, aligned"):
        simulator.execute_plan([base], [arm, arm], expected_state=state)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(RuntimeError, match="plan was stopped"):
        simulator.execute_plan([base], [arm], expected_state=state, cancelled=cancelled)
    assert controller.paths is None


def test_waits_for_controller_and_physical_end_pose(monkeypatch):
    simulator, controller, state = _simulator(monkeypatch)
    start, goal = state["base_config"], [0.30, 0.0, 0.0]
    arm = state["arm_joints"]
    with ThreadPoolExecutor(max_workers=1) as worker:
        executed = worker.submit(simulator.execute_plan, [start, goal], [arm, arm], timeout=1)
        assert controller.started.wait(0.5)
        assert controller.paths == ([arm, arm], [start, goal])
        controller.at_last_waypoint.set()
        assert not executed.done()
        state["base_config"] = goal
        assert executed.result(timeout=0.5) is True
    assert controller.stop_count == 1


def test_stopping_a_blocking_rpc_cancels_native_motion(monkeypatch):
    simulator, controller, state = _simulator(monkeypatch)
    simulator._active_run = ({}, {}, {})
    with ThreadPoolExecutor(max_workers=1) as worker:
        executed = worker.submit(simulator.call, "execute_joint_trajectory", {
            "trajectory_points": [state["arm_joints"]], "duration": 2.0,
        })
        assert controller.started.wait(0.5)
        simulator.stop_motion()
        assert executed.result(timeout=0.5) is False
    assert controller.stop_count == 2  # Clear previous whole-body motion, then cancel.
    assert controller.stop_monitor_count == 1
    with pytest.raises(RuntimeError, match="no longer active"):
        simulator.call("is_motion_done", {})


def test_backprojects_depth_in_metres_and_removes_background_and_robot():
    camera_from_world = np.eye(4)
    camera_from_world[:3, 3] = [1.0, 2.0, 0.8]
    observation = {
        "sensor_data": {"fetch_head": {
            "depth": np.array([[[[1000], [2000], [3000], [500], [0]]]]),
            "segmentation": np.array([[[[10], [0], [21], [10], [10]]]]),
        }},
        "sensor_param": {"fetch_head": {
            "extrinsic_cv": camera_from_world[None, :3],
            "intrinsic_cv": np.diag([2.0, 2.0, 1.0])[None],
        }},
    }
    points = _points_in_world(observation, {0, 21})
    np.testing.assert_allclose(points, [[-1.0, -2.0, 0.2]])


@pytest.mark.parametrize(("height", "success"), [(0.502, False), (0.58, True)])
def test_grasp_success_requires_an_observed_lift(monkeypatch, height, success):
    simulator, controller, state = _simulator(monkeypatch)
    simulator._active_run = (
        {"monitor": {"post_grasp_wait_s": 0}},
        {"model_id": "012_strawberry"},
        {**state, "map_source": "live_depth"},
    )
    monkeypatch.setattr(simulator, "_target_metadata", lambda: {"target_xyz": [0.2, 0.4, height]})
    monkeypatch.setattr(
        "demo.interactive.local.simulator.grasp_trial_result",
        lambda *args: {"success": True, "hold_success": True, "failure_reason": None},
    )

    result = simulator.finish_run(True, "held")

    assert result["hold_success"]
    assert result["success"] is success
    assert result["lift_height_m"] == pytest.approx(height - 0.5)
    assert result["failure_reason"] == (None if success else "insufficient_lift")
    assert controller.stop_monitor_count == 1
