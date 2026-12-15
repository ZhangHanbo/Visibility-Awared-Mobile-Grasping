#!/usr/bin/env python3
"""Run the published ManiSkill task list with optional measured lift scoring."""
import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml

# Fix library path to use conda environment's libraries
if sys.platform == "linux" and "CONDA_PREFIX" in os.environ:
    conda_lib = os.path.join(os.environ["CONDA_PREFIX"], "lib")
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if conda_lib not in current_ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{conda_lib}:{current_ld_path}"
        # Re-exec the script with updated LD_LIBRARY_PATH
        os.execv(sys.executable, sys.orig_argv)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


MAP_NAMES = {
    "capability_map_path": "capability_map.pkl",
    "reachability_map_path": "reachability_map.pkl",
    "torso_map_path": "torso_map.pkl",
}

FAILURE_COUNTS = {
    "dynamic_path_unaffected": "dynamic_interaction_failures",
    "collision": "collision_failures",
    "grasping_failure": "grasping_failures",
    "ik_failure": "ik_failures",
    "out_of_reachability": "out_of_reachability",
    "perception_failure": "perception_failure",
    "planning_failure": "planning_failures",
}


def empty_summary():
    return dict.fromkeys((
        "total_tasks", "successful_tasks", "failed_tasks",
        *FAILURE_COUNTS.values(), "dynamic_tasks", "dynamic_obstacle_spawned_tasks",
        "dynamic_path_affected_tasks", "dynamic_replans",
    ), 0)


def summarize_tasks(tasks):
    summary = empty_summary()
    for task in tasks:
        summary["total_tasks"] += 1
        if task["success"]:
            summary["successful_tasks"] += 1
        else:
            summary["failed_tasks"] += 1
            summary[FAILURE_COUNTS[task["failure_reason"]]] += 1
        if "dynamic_metrics" in task:
            metrics = task["dynamic_metrics"]
            summary["dynamic_tasks"] += 1
            summary["dynamic_obstacle_spawned_tasks"] += int(bool(metrics["obstacle_spawned"]))
            summary["dynamic_path_affected_tasks"] += int(bool(metrics["path_changed"]))
            summary["dynamic_replans"] += int(metrics["replan_count"])
    return summary


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def task_seed(seed, scene_id, task_id):
    """Derive a stable NumPy/Python seed for any scene/task execution order."""
    payload = f"{seed}:{scene_id}:{task_id}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "little")


def check_gripper_touching_object(
    sim_env, target_object_name: str, distance_threshold: float = 0.08
) -> bool:
    """
    Check if gripper is close enough to target object.
    Uses Euclidean distance between gripper links and target center.
    """
    import numpy as np
    import sapien

    robot = sim_env.agent.robot

    # Get all gripper links
    gripper_links: list[sapien.Link] = []
    for link in robot.links:
        link_name_lower: str = link.name.lower()
        if "gripper" in link_name_lower or "finger" in link_name_lower:
            gripper_links.append(link)

    # Find target object
    target_actor: sapien.Entity
    for actor in sim_env.env.unwrapped.scene.get_all_actors():
        if target_object_name in actor.name:
            target_actor = actor
            break

    # Get target position
    target_pos: np.ndarray = np.asarray(target_actor.pose.p, dtype=np.float32)

    # Check distance from each gripper link to target
    for gripper_link in gripper_links:
        gripper_pos: np.ndarray = np.asarray(gripper_link.pose.p, dtype=np.float32)

        distance: float = float(np.linalg.norm(gripper_pos - target_pos))

        if distance <= distance_threshold:
            return True

    return False


def init_worker(gpu_queue):
    import os

    # Get assigned GPU ID from queue
    gpu_id = gpu_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


def process_single_scene(args):
    (
        scene_id, scene_data, config_path, force_no_render, trajectory_dir,
        task_ids, map_source, seed, minimum_lift_m, command_lift_m,
        checkpoint_dir, sim_backend, render_backend,
    ) = args

    with open(config_path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    tasks = scene_data["grasp_tasks"]
    selected = list(range(len(tasks))) if task_ids is None else task_ids
    checkpoint_dir = Path(checkpoint_dir) / scene_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    completed = {}
    for task_id in selected:
        checkpoint = checkpoint_dir / f"task_{task_id:03d}.json"
        if checkpoint.is_file():
            completed[task_id] = json.loads(checkpoint.read_text())
    pending = [task_id for task_id in selected if task_id not in completed]
    if pending:
        import numpy as np
        import torch

        from grasp_anywhere.benchmark.maniskill_task import (
            build_scheduler,
            canonical_map_path,
            configure_benchmark,
            initialize_live_depth,
            reset_scene,
            run_grasp_trial,
            scene_seed,
            settled_target_position,
        )
        from grasp_anywhere.envs.maniskill.maniskill_env_mpc import ManiSkillEnv
        from grasp_anywhere.utils.logger import log

        render_mode = config.get("debug", {}).get("render_mode", "human")
        if force_no_render or render_mode == "None":
            render_mode = None
        maps = [str(canonical_map_path(scene_data))] if map_source == "canonical" else []
        if sys.platform == "darwin":
            from experiments.grasp_demo.simulator import configure_macos_renderer

            configure_macos_renderer()
        sim_env = ManiSkillEnv(
            env_id="ReplicaCAD_SceneManipulation-v1", robot_uids="fetch",
            render_mode=render_mode, sim_backend=sim_backend, render_backend=render_backend,
        )
        try:
            for task_id in pending:
                started = datetime.now()
                current_seed = None
                if seed is not None:
                    current_seed = task_seed(seed, scene_id, task_id)
                    random.seed(current_seed)
                    np.random.seed(current_seed)
                    torch.manual_seed(current_seed)
                task = tasks[task_id]
                model_id = task["model_id"]
                log.info("%s task %s/%s: %s", scene_id, task_id + 1, len(tasks), model_id)
                spawned = reset_scene(sim_env, scene_seed(scene_id, scene_data), tasks, task_id)
                target = spawned[task_id]
                baseline = (
                    settled_target_position(sim_env, target) if minimum_lift_m is not None else None
                )
                configure_benchmark(sim_env, config, task)
                scheduler = build_scheduler(sim_env, config, config_path, maps)
                if command_lift_m is not None:
                    scheduler.grasp_planner.lift_height_m = command_lift_m
                if map_source == "live_depth":
                    initialize_live_depth(sim_env, scheduler.robot)
                elif not len(scheduler.robot.scene.current_environment()):
                    raise RuntimeError(f"Canonical scene map contains no usable points: {maps[0]}")
                result, trajectory = run_grasp_trial(
                    sim_env, scheduler, config, task_id, model_id, task["position"], target.name,
                    record_trajectory=trajectory_dir is not None,
                    minimum_lift_m=minimum_lift_m, target_actor=target,
                    starting_z=None if baseline is None else float(baseline[2]),
                )
                # Retain the legacy result schema and exact catalog position.
                del result["planner_success"], result["planner_message"]
                result["position"] = task["position"]
                result["trial_seed"] = current_seed
                result["elapsed_s"] = (datetime.now() - started).total_seconds()
                if trajectory is not None and trajectory_dir is not None:
                    filename = f"{scene_id}_task{task_id:03d}_{model_id}.npy"
                    np.save(Path(trajectory_dir) / filename, trajectory)
                    result["trajectory_file"] = filename

                write_json(checkpoint_dir / f"task_{task_id:03d}.json", result)
                completed[task_id] = result
                log.info(
                    "%s task %s: %s | Collision free: %s | Hold success: %s | Lift: %s",
                    scene_id, task_id, "SUCCESS" if result["success"] else "FAILED",
                    not result["collision_detected"], result["hold_success"], result.get("lift_height_m"),
                )
                if "dynamic_metrics" in result:
                    metrics = result["dynamic_metrics"]
                    log.info(
                        "Dynamic obstacle: spawned=%s | path_changed=%s | replans=%s",
                        metrics["obstacle_spawned"], metrics["path_changed"], metrics["replan_count"],
                    )
        except Exception:
            log.exception("Trial failed before checkpointing scene %s", scene_id)
            raise
        finally:
            sim_env.close()
    measured = [completed[task_id] for task_id in selected]
    summary = summarize_tasks(measured)
    success_rate = summary["successful_tasks"] / len(measured) if measured else 0.0
    return scene_id, {"tasks": measured, "scene_success_rate": success_rate}, summary


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_benchmark():
    from grasp_anywhere.benchmark.maniskill_task import canonical_map_path
    from grasp_anywhere.utils.logger import log

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--parallel", action="store_true", help="Run scenes in parallel without a viewer")
    parser.add_argument("-n", "--num-processes", type=int, default=10)
    parser.add_argument("-c", "--config", default="grasp_anywhere/configs/maniskill_fetch.yaml")
    parser.add_argument("-t", "--save-trajectory", action="store_true")
    parser.add_argument("-g", "--gpus", default="2,3", help="Comma-separated CUDA device IDs")
    parser.add_argument("--benchmark", type=Path, default=Path("resources/grasp_benchmark.json"))
    parser.add_argument("--scenes", nargs="+", help="Limit the run to these benchmark scene IDs")
    parser.add_argument("--task-ids", nargs="+", type=int, help="Zero-based task IDs in each selected scene")
    parser.add_argument("--map-source", choices=("canonical", "live_depth"), default="canonical")
    parser.add_argument("--maps-dir", type=Path, help="Directory containing the three Fetch kinematic maps")
    parser.add_argument("--seed", type=int, help="Derive deterministic local planner seeds per task")
    parser.add_argument("--minimum-lift-m", type=float, help="Minimum object center rise throughout the stable hold")
    parser.add_argument("--command-lift-m", type=float, help="Override the planner's post-grasp retreat with a vertical lift")
    parser.add_argument("--headless", action="store_true", help="Disable the viewer, preserving head RGB-D rendering")
    parser.add_argument("--sim-backend", help="Override the ManiSkill physics backend")
    parser.add_argument("--render-backend", help="Override the ManiSkill sensor rendering backend")
    parser.add_argument("--run-dir", type=Path, help="Write results and per-task checkpoints to this directory")
    parser.add_argument("--resume", action="store_true", help="Resume the same configuration and inputs in --run-dir")
    args = parser.parse_args()

    if args.resume and args.run_dir is None:
        parser.error("--resume requires --run-dir")
    if args.num_processes < 1:
        parser.error("--num-processes must be positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be a nonnegative integer")
    for flag, value in (
        ("--minimum-lift-m", args.minimum_lift_m), ("--command-lift-m", args.command_lift_m),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be finite and positive")
    try:
        gpus = [int(gpu.strip()) for gpu in args.gpus.split(",")]
    except ValueError:
        parser.error("--gpus must contain comma-separated integer device IDs")

    benchmark_path = args.benchmark.expanduser().resolve()
    benchmark_data = json.loads(benchmark_path.read_text())
    if args.scenes is not None:
        unknown_scenes = sorted(set(args.scenes) - set(benchmark_data))
        if unknown_scenes:
            parser.error(f"Unknown scene IDs: {', '.join(unknown_scenes)}")
        benchmark_data = {scene_id: benchmark_data[scene_id] for scene_id in args.scenes}
    if not benchmark_data:
        parser.error("No benchmark scenes were selected.")
    if args.task_ids is not None:
        args.task_ids = sorted(set(args.task_ids))
    for scene_id, scene in benchmark_data.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", scene_id):
            parser.error(f"Invalid scene ID: {scene_id}")
        if args.task_ids is not None and not all(0 <= i < len(scene["grasp_tasks"]) for i in args.task_ids):
            parser.error(f"Task IDs out of range for {scene_id}")
    if args.map_source == "canonical":
        missing = [
            scene_id for scene_id, scene in benchmark_data.items()
            if (path := canonical_map_path(scene)) is None or not path.is_file()
        ]
        if missing:
            parser.error(
                f"Missing canonical point clouds for {', '.join(missing)}. "
                "Supply the scene maps or explicitly select --map-source live_depth."
            )

    config_path = Path(args.config).expanduser().resolve()
    run_config = yaml.safe_load(config_path.read_text())
    planning = run_config.setdefault("planning", {})
    benchmark = run_config.get("benchmark", {})
    if args.map_source == "live_depth" and run_config.get("environment", {}).get("scene_mode") == "static":
        parser.error("--map-source live_depth requires a scene mode that uses camera observations")
    if args.minimum_lift_m is not None:
        monitor = run_config.get("monitor", {})
        hold_seconds = float(monitor.get("hold_seconds", 0))
        if hold_seconds < 2 or float(monitor.get("post_grasp_wait_s", hold_seconds + 0.2)) < hold_seconds:
            parser.error("--minimum-lift-m requires at least two seconds of monitored hold")

    maps_dir = args.maps_dir.expanduser().resolve() if args.maps_dir is not None else None
    if maps_dir is not None:
        for key, filename in MAP_NAMES.items():
            planning[key] = str(maps_dir / filename)
        # Preserve the planner's existing behavior when a precomputed costmap was supplied.
        robot = run_config.setdefault("robot", {})
        if robot.get("costmap_path") in (None, "None"):
            robot["costmap_path"] = str(maps_dir / "costmap.npz")
    map_checksums = {}
    for key in MAP_NAMES:
        value = planning.get(key)
        if value is None or not (map_path := Path(value).expanduser().resolve()).is_file():
            parser.error(f"Required kinematic map {key} is missing: {value}")
        planning[key] = str(map_path)
        map_checksums[key] = sha256_file(map_path)

    scheduler_type = planning.get("scheduler_type", "default")
    if scheduler_type == "default":
        prefix = "novel" if run_config.get("gaze", {}).get("velocity_weight", 1.0) == 0 else "ours"
    else:
        prefix = {
            "sequential": "seq", "nav_manip": "nam", "nav_prepose": "nap", "closed_loop": "clp",
        }.get(scheduler_type, scheduler_type)
    suffix = "dyn" if benchmark.get("enable_dynamic_challenges", False) else "static"
    method = f"{prefix}_{suffix}"
    timestamp = datetime.now()
    if args.run_dir is None:
        run_dir = Path("results") / method / f"run_{timestamp:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    else:
        run_dir = args.run_dir.expanduser()
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    no_render = args.parallel or args.headless
    planned_tasks = sum(len(scene["grasp_tasks"]) for scene in benchmark_data.values())
    if args.task_ids is not None:
        planned_tasks = len(benchmark_data) * len(args.task_ids)
    effective_config = yaml.safe_dump(run_config, sort_keys=True)
    provenance = {
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(effective_config.encode()).hexdigest(),
        "scheduler_type": scheduler_type,
        "method_name": method,
        "replanning_check_interval_s": planning.get("replanning_check_interval_s", 0.5),
        "nav_trigger_distance": benchmark.get("nav_trigger_distance", 1.7),
        "benchmark": benchmark,
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": sha256_file(benchmark_path),
        "scenes": args.scenes,
        "task_ids": args.task_ids,
        "map_source": args.map_source,
        "map_sha256": map_checksums,
        "seed": args.seed,
        "minimum_lift_m": args.minimum_lift_m,
        "command_lift_m": args.command_lift_m,
        "headless": no_render,
        "sim_backend": args.sim_backend,
        "render_backend": args.render_backend,
        "save_trajectory": args.save_trajectory,
    }

    results_file = run_dir / "benchmark_results.json"
    with (run_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A benchmark process already owns {run_dir}")
        if args.resume:
            if not results_file.is_file():
                parser.error(f"No saved benchmark to resume in {run_dir}")
            previous = json.loads(results_file.read_text())
            if previous["config"] != provenance:
                parser.error("Resume requires the same benchmark, configuration, and map contents")
            timestamp_text = previous["timestamp"]
        else:
            if results_file.exists() or (run_dir / "tasks").exists():
                parser.error(f"{run_dir} already contains benchmark data. Use --resume or a fresh directory.")
            timestamp_text = timestamp.isoformat()

        config_snapshot = run_dir / "effective_config.yaml"
        config_snapshot.write_text(effective_config)
        trajectory_dir = run_dir / "trajectories" if args.save_trajectory else None
        if trajectory_dir is not None:
            trajectory_dir.mkdir(exist_ok=True)
        results = {
            "timestamp": timestamp_text, "config": provenance, "scenes": {},
            "summary": empty_summary(), "planned_tasks": planned_tasks,
        }
        write_json(results_file, results)
        log.info("%s | %s planned tasks | Checkpoints: %s", method, planned_tasks, run_dir / "tasks")

        jobs = [
            (
                scene_id, scene, str(config_snapshot), no_render, trajectory_dir,
                args.task_ids, args.map_source, args.seed, args.minimum_lift_m, args.command_lift_m,
                run_dir / "tasks", args.sim_backend, args.render_backend,
            )
            for scene_id, scene in benchmark_data.items()
        ]

        def save_scene(scene_result):
            scene_id, measured, summary = scene_result
            results["scenes"][scene_id] = measured
            for key, value in summary.items():
                results["summary"][key] += value
            write_json(results_file, results)

        if args.parallel:
            context = multiprocessing.get_context("spawn")
            workers = min(len(jobs), args.num_processes)
            queue = context.Queue()
            for index in range(workers):
                queue.put(gpus[index % len(gpus)])
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=context, initializer=init_worker, initargs=(queue,),
            ) as pool:
                futures = {pool.submit(process_single_scene, job): job[0] for job in jobs}
                for future in as_completed(futures):
                    try:
                        save_scene(future.result())
                    except Exception:
                        log.exception("Benchmark scene %s stopped before completion", futures[future])
                        for pending in futures:
                            pending.cancel()
                        raise
        else:
            for job in jobs:
                save_scene(process_single_scene(job))

        measured = results["summary"]["total_tasks"]
        if measured != planned_tasks:
            raise RuntimeError(f"Expected {planned_tasks} measured trials, but received {measured}")
        successful = results["summary"]["successful_tasks"]
        log.info("Success rate: %.1f%% (%s/%s)", 100 * successful / measured, successful, measured)
        log.info("Final results saved to: %s", results_file)


if __name__ == "__main__":
    run_benchmark()
