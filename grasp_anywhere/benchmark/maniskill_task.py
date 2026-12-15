"""Shared scene setup and grasp evaluation for the ManiSkill benchmark and demo."""

import re
import time
import uuid
from pathlib import Path

import numpy as np


def scene_seed(scene_id, scene_data):
    seed = scene_data.get("seed")
    if seed is None:
        suffix = re.search(r"(\d+)$", scene_id)
        seed = int(suffix[1]) if suffix else 0
    return seed


def canonical_map_path(scene_data):
    path = scene_data.get("canonical_map_path")
    return Path(path).expanduser().resolve() if path else None


def reset_scene(sim_env, seed, grasp_tasks, task_id, target_position=None):
    """Reset one apartment and spawn all benchmark objects, indexed by task ID."""
    import sapien
    from mani_skill.utils.building import actors

    sim_env.reset(seed=seed)
    with sim_env._env_lock:
        env = sim_env.env.unwrapped
        spawned = []
        for index, task in enumerate(grasp_tasks):
            position = task["position"]
            if index == task_id and target_position is not None:
                position = target_position
            position = np.asarray(position, dtype=np.float32).reshape(-1, 3)[0]
            orientation = np.asarray(task["orientation"], dtype=np.float32).reshape(-1, 4)[0]
            model_id = task["model_id"]
            builder = actors.get_actor_builder(env.scene, id=f"ycb:{model_id}")
            builder.initial_pose = sapien.Pose(p=position, q=orientation)
            name = f"ycb_{model_id}_{uuid.uuid4().hex[:8]}"
            spawned.append(builder.build(name=name))
    return spawned


def configure_benchmark(sim_env, config, task):
    benchmark = config.get("benchmark", {})
    manager = sim_env.benchmark_manager
    manager.enabled = bool(benchmark.get("enable_dynamic_challenges", False))
    manager.nav_trigger_distance = float(benchmark.get("nav_trigger_distance", 1.7))
    settings = {
        "nav_obstacle_speed": ("obstacle_speed", float),
        "nav_obstacle_xy_scale": ("nav_obstacle_xy_scale", float),
        "nav_obstacle_min_xy_scale": ("nav_obstacle_min_xy_scale", float),
        "nav_spawn_preferred_distance": ("nav_spawn_preferred_distance", float),
        "nav_spawn_distance_min": ("nav_spawn_distance_min", float),
        "nav_spawn_distance_max": ("nav_spawn_distance_max", float),
        "nav_path_change_threshold": ("nav_path_change_threshold", float),
        "enable_manipulation_obstacles": ("enable_manipulation_obstacles", bool),
    }
    for key, (attribute, convert) in settings.items():
        if key in benchmark:
            setattr(manager, attribute, convert(benchmark[key]))
    manager.set_current_obstacle_config(task.get("dynamic_obstacle") or None)


def build_scheduler(sim_env, config, config_path, static_pcd_paths):
    from grasp_anywhere.core.closed_loop_scheduler import ClosedLoopScheduler
    from grasp_anywhere.core.nav_manip_scheduler import NavManipScheduler
    from grasp_anywhere.core.nav_prepose_scheduler import NavPreposeScheduler
    from grasp_anywhere.core.scheduler import Scheduler
    from grasp_anywhere.core.sequential_scheduler import SequentialScheduler
    from grasp_anywhere.robot.fetch import Fetch
    from grasp_anywhere.utils.logger import log

    robot = Fetch(
        config_path=config_path, robot_env=sim_env, static_pcd_paths=static_pcd_paths
    )
    classes = {
        "sequential": SequentialScheduler,
        "nav_manip": NavManipScheduler,
        "nav_prepose": NavPreposeScheduler,
        "closed_loop": ClosedLoopScheduler,
    }
    scheduler_type = config.get("planning", {}).get("scheduler_type", "default")
    scheduler_class = classes.get(scheduler_type, Scheduler)
    log.info("Using %s", scheduler_class.__name__)
    return scheduler_class(robot=robot, config_path=config_path)


def initialize_live_depth(sim_env, robot):
    """Seed the collision map with one synchronized live head-camera frame."""
    snapshot = sim_env.get_sensor_snapshot()
    if snapshot is None:
        raise RuntimeError("The simulator has no head-camera frame for live depth.")
    joints = dict(zip(*snapshot["joint_states"]))
    robot.scene.update(
        snapshot["depth"], snapshot["intrinsics"],
        robot.compute_camera_pose_from_joints(joints), joints,
    )


def _actor_position(actor):
    position = actor.pose.p
    if hasattr(position, "detach"):
        position = position.detach().cpu().numpy()
    position = np.asarray(position, dtype=float).reshape(3)
    if not np.all(np.isfinite(position)):
        raise RuntimeError("The simulator returned a nonfinite target pose.")
    return position


def settled_target_position(sim_env, actor):
    """Read target XYZ after the newly spawned object has settled."""
    deadline = time.monotonic() + 3.0
    stable_checks = 0
    time.sleep(0.15)
    while time.monotonic() < deadline:
        sim_env.raise_if_background_failed()
        with sim_env._env_lock:
            static = bool(actor.is_static().item())
            stable_checks = stable_checks + 1 if static else 0
            if stable_checks == 3:
                return _actor_position(actor)
        time.sleep(0.07)
    raise RuntimeError("The benchmark target did not settle within three seconds.")


def _observe_lift_during_hold(sim_env, actor, starting_z, hold_wait):
    """Sample the target through the post-grasp hold interval."""
    minimum_height = np.inf
    deadline = time.monotonic() + hold_wait
    while True:
        with sim_env._env_lock:
            final_z = float(_actor_position(actor)[2])
        minimum_height = min(minimum_height, final_z - starting_z)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    return minimum_height, final_z


def run_grasp_trial(
    sim_env,
    scheduler,
    config,
    task_id,
    model_id,
    position,
    actor_name,
    *,
    max_attempts=5,
    record_trajectory=False,
    minimum_lift_m=None,
    target_actor=None,
    starting_z=None,
):
    """Run one planner invocation and evaluate the monitored hold and collisions."""
    object_pcd = np.asarray(position, dtype=np.float32).reshape(1, 3)
    monitor = config.get("monitor", {})
    hold_seconds = float(monitor.get("hold_seconds", 0.0))
    hold_wait = float(monitor.get("post_grasp_wait_s", hold_seconds + 0.2))
    if minimum_lift_m is not None:
        if target_actor is None or starting_z is None:
            raise ValueError("Measuring lift requires the target actor and settled starting height.")
        if hold_seconds < 2.0 or hold_wait < hold_seconds:
            raise ValueError("Measuring benchmark lift requires at least two seconds of monitored hold.")
    sim_env.start_monitoring(
        actor_name,
        hold_seconds=hold_seconds,
        contact_force_threshold=float(monitor.get("contact_force_threshold", 0.001)),
    )
    trajectory = None
    try:
        if record_trajectory:
            sim_env.start_trajectory_recording()
        planner_success, planner_message = scheduler.grasp_anywhere(
            object_pcd, max_attempts=max_attempts, target_model_id=actor_name
        )
        sim_env.raise_if_background_failed()
        # The hold timer starts after the planner has returned from the lift.
        sim_env.arm_hold_monitoring()
        if minimum_lift_m is None:
            time.sleep(hold_wait)
        else:
            minimum_observed_lift, final_z = _observe_lift_during_hold(
                sim_env, target_actor, starting_z, hold_wait,
            )
        sim_env.raise_if_background_failed()
    finally:
        sim_env.stop_monitoring()
        if record_trajectory:
            trajectory = sim_env.stop_trajectory_recording()

    result = grasp_trial_result(
        sim_env, config, task_id, model_id, position, planner_success, planner_message
    )
    if minimum_lift_m is not None:
        result.update(
            settled_start_z_m=starting_z,
            final_z_m=final_z,
            lift_height_m=final_z - starting_z,
            minimum_observed_lift_m=minimum_observed_lift,
            lift_success=bool(minimum_observed_lift >= minimum_lift_m),
        )
        if result["success"] and not result["lift_success"]:
            result.update(success=False, failure_reason="grasping_failure")
    return result, trajectory


def grasp_trial_result(
    sim_env, config, task_id, model_id, position, planner_success, planner_message
):
    """Build the benchmark result using physical outcomes measured by the simulator."""
    collision, touched, held, collision_pairs = sim_env.get_hold_monitoring_results()
    result = {
        "task_id": task_id,
        "model_id": model_id,
        "position": np.asarray(position, dtype=np.float32).reshape(3).tolist(),
        "collision_detected": bool(collision),
        "collision_pairs": collision_pairs,
        "gripper_touched_object": bool(touched),
        "hold_success": bool(held),
        "planner_success": bool(planner_success),
        "planner_message": str(planner_message),
    }
    if sim_env.benchmark_manager.enabled:
        metrics = sim_env.benchmark_manager.get_task_metrics()
        result["dynamic_metrics"] = metrics
        result["dynamic_path_affected"] = bool(metrics["path_changed"])
        if (
            config.get("benchmark", {}).get("require_dynamic_path_change", True)
            and not result["dynamic_path_affected"]
        ):
            result.update(success=False, failure_reason="dynamic_path_unaffected")
            return result

    failure_reason = None
    if collision:
        failure_reason = "collision"
    elif not held:
        if planner_success:
            failure_reason = "grasping_failure"
        elif "IK_FAILED" in planner_message:
            failure_reason = "ik_failure"
        elif "OUT_OF_REACHABILITY" in planner_message:
            failure_reason = "out_of_reachability"
        elif "PERCEPTION_FAILURE" in planner_message:
            failure_reason = "perception_failure"
        else:
            failure_reason = "planning_failure"
    result.update(success=failure_reason is None, failure_reason=failure_reason)
    return result
