"""Execute mobile-grasping motion in the local ManiSkill simulation."""

import platform
import threading
import time

import numpy as np

from experiments.grasp_demo.simulator import Simulator, _camera_to_world, _numpy, _single
from grasp_anywhere.benchmark.maniskill_task import configure_benchmark, grasp_trial_result

from ..protocol.messages import EnvOp


def _base_state_matches(actual, expected, position_tolerance, yaw_tolerance):
    delta = np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float)
    yaw = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
    return np.linalg.norm(delta[:2]) <= position_tolerance and abs(yaw) <= yaw_tolerance


def _arm_state_matches(actual, expected, torso_tolerance, arm_tolerance):
    delta = np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float)
    return abs(delta[0]) <= torso_tolerance and (np.abs(delta[1:]) <= arm_tolerance).all()


def _points_in_world(observation, excluded_instances):
    sensor = observation["sensor_data"]["fetch_head"]
    params = observation["sensor_param"]["fetch_head"]
    depth = _single(sensor["depth"], 3)[..., 0].astype(float) / 1000.0
    instances = _single(sensor["segmentation"], 3)[..., 0]
    intrinsics = _single(params["intrinsic_cv"], 2)
    world_from_camera = _camera_to_world(params["extrinsic_cv"])
    valid = (depth > 0) & np.isfinite(depth) & ~np.isin(instances, list(excluded_instances))
    rows, cols = np.nonzero(valid)
    pixels = np.column_stack((cols, rows, np.ones_like(rows)))
    camera_points = np.linalg.solve(intrinsics, pixels.T).T * depth[rows, cols, None]
    points = camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    # The planner treats the floor separately. Match the scene map's 5 cm voxels.
    points = points[points[:, 2] > 0.1]
    _, first = np.unique(np.floor(points / 0.05), axis=0, return_index=True)
    return points[np.sort(first)].astype(np.float32)


class LocalSimulator(Simulator):
    """Own the local scene, sensors, rendering, and physical motion of Fetch."""

    def __init__(self, width=960, height=720, fps=8, *, render_backend=None):
        super().__init__(width, height, fps)
        self._render_backend = render_backend
        self._commands = threading.RLock()
        self._cancelled = threading.Event()
        self._active_run = None
        self._manual_execution = False

    @property
    def robot_env(self):
        self._require_selection()
        if self._env is None:
            raise RuntimeError("Load a scene preview before using the simulator.")
        return self._env

    def _make_env(self):
        from grasp_anywhere.envs.maniskill.maniskill_env_mpc import ManiSkillEnv

        return ManiSkillEnv(
            env_id="ReplicaCAD_SceneManipulation-v1",
            robot_uids="fetch",
            render_mode="rgb_array",
            render_camera_size=self._size,
            sim_backend="physx_cpu",
            render_backend=self._render_backend or ("cpu" if platform.system() == "Darwin" else "gpu"),
        )

    def capture_frame(self):
        self.robot_env.raise_if_background_failed()
        return self._run_frame()

    def _target_metadata(self):
        actor = self._actors[self._task_id]
        return {
            "scene_id": self._scene_id,
            "task_id": self._task_id,
            "target_actor": actor.name,
            "target_xyz": _numpy(actor.pose.p).reshape(3).tolist(),
        }

    def prepare_run(self, config, *, map_source="live_depth"):
        """Reset the selected scene and arm local collision/contact monitoring."""
        self._require_selection()
        with self._commands:
            if self._active_run is not None or self._manual_execution:
                raise RuntimeError("A simulator run is already in progress.")
            if map_source not in {"auto", "canonical", "live_depth"}:
                raise ValueError("Select auto, canonical, or live depth for the scene map.")
            self._cancelled.clear()
            position = self._reset(self._position)
            self._set_camera()
            env = self.robot_env
            task = self._scene_data["grasp_tasks"][self._task_id]
            monitor = config.get("monitor", {})
            with env._env_lock:
                metadata = self._target_metadata()
                metadata["target_xyz"] = position.tolist()
                metadata["base_joint_names"] = list(env.agent.base_joint_names)
                metadata["base_qpos_offset"] = env._qpos_base_offset.tolist()
                metadata["target_segmentation_id"] = env.get_target_segmentation_id(metadata["target_actor"])
                metadata["map_source"] = map_source
            configure_benchmark(env, config, task)
            env.start_monitoring(
                metadata["target_actor"],
                hold_seconds=float(monitor.get("hold_seconds", 0.0)),
                contact_force_threshold=float(monitor.get("contact_force_threshold", 0.001)),
            )
            self._active_run = (config, task, metadata)
            return metadata.copy()

    def finish_run(self, planner_success, planner_message, *, map_source=None):
        """Measure the sustained hold and actual lift above the starting pose."""
        with self._commands:
            run = self._active_run
            if run is None or self._cancelled.is_set():
                raise RuntimeError("The simulator run is no longer active.")
            config, task, metadata = run
            env = self.robot_env
            env.arm_hold_monitoring()
        monitor = config.get("monitor", {})
        hold_seconds = float(monitor.get("hold_seconds", 0.0))
        cancelled = self._cancelled.wait(float(monitor.get("post_grasp_wait_s", hold_seconds + 0.2)))
        with self._commands:
            if self._active_run is not run:
                raise RuntimeError("The simulator run was stopped.")
            try:
                env.stop_monitoring()
                if cancelled or self._cancelled.is_set():
                    raise RuntimeError("The simulator run was stopped.")
                env.raise_if_background_failed()
                result = grasp_trial_result(
                    env, config, metadata["task_id"], task["model_id"],
                    metadata["target_xyz"], planner_success, planner_message,
                )
                with env._env_lock:
                    target_z = self._target_metadata()["target_xyz"][2]
                lift_height_m = target_z - metadata["target_xyz"][2]
                result.update(
                    scene_id=metadata["scene_id"],
                    map_source=map_source or metadata["map_source"],
                    lift_height_m=lift_height_m,
                )
                if result["success"] and lift_height_m < 0.03:
                    result.update(success=False, failure_reason="insufficient_lift")
                return result
            finally:
                env.stop_all_motion()
                self._active_run = None

    def call(self, op, args):
        """Dispatch one validated planning command to the live local RobotEnv."""
        op = EnvOp(op)
        with self._commands:
            run = self._active_run
            if run is None or self._cancelled.is_set():
                raise RuntimeError("The simulator run is no longer active.")
            env = self.robot_env
            env.raise_if_background_failed()
            if op == "get_camera_pose":
                with env._env_lock:
                    extrinsic = env._get_head_camera().get_params()["extrinsic_cv"]
                    return _camera_to_world(extrinsic)
            if op in {"spawn_manipulation_obstacles", "record_navigation_replan"}:
                with env._lock, env._env_lock:
                    getattr(env, op)(**args)
                return None
            if op != "execute_joint_trajectory":
                return getattr(env, op)(**args)

            # Run the same queued arm motion as RobotEnv's blocking operation,
            # releasing the command lock while waiting so a disconnect can stop it.
            points, duration = args["trajectory_points"], args["duration"]
            if not len(points):
                return True
            env.stop_whole_body_motion()
            if not env.start_joint_trajectory_async(points, duration):
                return False
        deadline = time.monotonic() + 2 * duration
        while not env.is_motion_done():
            delay = min(0.05, deadline - time.monotonic())
            if delay <= 0 or self._cancelled.wait(delay):
                break
            if self._active_run is not run:
                return False
        with self._commands:
            if self._active_run is not run or self._cancelled.is_set():
                return False
            if env.is_motion_done():
                return True
            env.stop_whole_body_motion()
            return False

    def stop_motion(self):
        """Stop native motion and invalidate the current planner execution."""
        self._cancelled.set()
        with self._commands:
            if self._env is not None:
                self._env.stop_all_motion()
                if self._active_run is not None:
                    self._env.stop_monitoring()
            self._active_run = None

    def close(self):
        self.stop_motion()
        with self._commands:
            super().close()

    def _motion_snapshot(self, env):
        state = self._target_metadata()
        robot = env.agent.robot
        joints = dict(zip((joint.name for joint in robot.active_joints), _numpy(robot.qpos).reshape(-1)))
        gripper_link = env.agent.tcp
        arm_joint_names = ("torso_lift_joint", *env.agent.arm_joint_names)
        state.update(
            base_config=list(env.get_base_pose_from_joints(joints)),
            arm_joints=[float(joints[name]) for name in arm_joint_names],
            world_from_gripper=_single(gripper_link.pose.to_transformation_matrix(), 2).tolist(),
        )
        return state

    def motion_snapshot(self):
        """Read actor identity and actual Fetch joint/link state without changing it."""
        env = self.robot_env
        env.raise_if_background_failed()
        with env._lock, env._env_lock:
            return self._motion_snapshot(env)

    def planning_context(self):
        """Capture the current pose and a world-frame obstacle cloud for standalone planning."""
        env = self.robot_env
        env.raise_if_background_failed()
        with env._lock, env._env_lock:
            state = self._motion_snapshot(env)
            observation = env.env.unwrapped.get_obs()
            excluded = {0}
            excluded.update(int(_numpy(link.per_scene_id).item()) for link in env.agent.robot.links)
        state["obstacle_points"] = _points_in_world(observation, excluded).tolist()
        return state

    def execute_plan(self, base_path, arm_path, *, expected_state=None, timeout=20.0, cancelled=None):
        """Execute an explicitly accepted plan through the native velocity controller."""
        base = np.asarray(base_path, dtype=float)
        arm = np.asarray(arm_path, dtype=float)
        if (
            base.ndim != 2 or not len(base) or base.shape[1] != 3
            or arm.shape != (len(base), 8) or not np.isfinite(base).all() or not np.isfinite(arm).all()
            or not np.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("A motion plan needs finite, aligned (N,3) base and (N,8) arm waypoints.")

        with self._commands:
            if self._active_run is not None or self._manual_execution:
                raise RuntimeError("A simulator run is already in progress.")
            current = self.motion_snapshot()
            if expected_state is not None and not self._matches_plan_state(current, expected_state):
                raise ValueError("The scene or robot moved after planning. Generate a new plan.")
            if not (
                _base_state_matches(current["base_config"], base[0], 0.05, 0.10)
                and _arm_state_matches(current["arm_joints"], arm[0], 0.03, 0.10)
            ):
                raise ValueError("The plan's first waypoint does not match the current robot pose.")
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("The motion plan was stopped.")
            self._cancelled.clear()
            env = self.robot_env
            if not env.start_whole_body_motion(arm.tolist(), base.tolist()):
                env.stop_all_motion()
                raise RuntimeError("The local controller did not accept the motion plan.")
            self._manual_execution = True

        deadline = time.monotonic() + timeout
        try:
            while not self._cancelled.is_set() and time.monotonic() < deadline:
                if cancelled is not None and cancelled.is_set():
                    raise RuntimeError("The motion plan was stopped.")
                if env.is_motion_done():
                    current = self.motion_snapshot()
                    if (
                        _base_state_matches(current["base_config"], base[-1], 0.03, 0.075)
                        and _arm_state_matches(current["arm_joints"], arm[-1], 0.015, 0.075)
                    ):
                        with self._commands:
                            if not self._cancelled.is_set():
                                return True
                self._cancelled.wait(0.05)
            if self._cancelled.is_set():
                raise RuntimeError("The motion plan was stopped.")
            raise TimeoutError("The robot did not reach the final waypoint before the timeout.")
        finally:
            with self._commands:
                env.stop_all_motion()
                self._manual_execution = False

    @staticmethod
    def _matches_plan_state(current, expected):
        keys = ("target_xyz", "base_config", "arm_joints")
        if any(np.shape(expected.get(key)) != np.shape(current[key]) for key in keys):
            return False
        return (
            all(current[key] == expected.get(key) for key in ("scene_id", "task_id", "target_actor"))
            and np.linalg.norm(np.asarray(current["target_xyz"]) - expected["target_xyz"]) <= 0.02
            and _base_state_matches(current["base_config"], expected["base_config"], 0.02, 0.04)
            and _arm_state_matches(current["arm_joints"], expected["arm_joints"], 0.015, 0.04)
        )
