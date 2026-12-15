"""Run the existing Fetch scheduler against a remote simulator command channel."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from demo.interactive.protocol.messages import Error, Finished, Start

ROOT = Path(__file__).resolve().parents[3]
MAPS = {
    "capability_map_path": "capability_map.pkl",
    "reachability_map_path": "reachability_map.pkl",
    "torso_map_path": "torso_map.pkl",
}
LOG = logging.getLogger(__name__)


def missing_scheduler_maps(maps_dir):
    return [name for name in MAPS.values() if not (maps_dir / name).is_file()]


def _scene_pointcloud(start, maps_dir):
    benchmark_path = ROOT / "resources" / "grasp_benchmark.json"
    with benchmark_path.open(encoding="utf-8") as handle:
        scene = json.load(handle).get(start.scene_id)
    if scene is None or not 0 <= start.task_id < len(scene.get("grasp_tasks", [])):
        raise ValueError(f"Unknown benchmark scene/task: {start.scene_id}/{start.task_id}")

    if start.map_source == "live_depth":
        return "live_depth", []
    relative = scene.get("canonical_map_path")
    if relative:
        filename = Path(relative).name
        candidates = (
            maps_dir / "benchmark" / "canonical_maps" / filename,
            maps_dir / "canonical_maps" / filename,
            ROOT / relative,
        )
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is not None:
            return "canonical", [str(path)]
    if start.map_source == "canonical":
        raise FileNotFoundError(f"Canonical point cloud unavailable for scene {start.scene_id}")
    return "live_depth", []


def _run(connection, start, maps_dir, detector_urls):
    from demo.interactive.remote.robot_env import RemoteRobotEnv
    from experiments.grasp_demo.worker import make_config
    from grasp_anywhere.benchmark.maniskill_task import build_scheduler

    map_source, pointclouds = _scene_pointcloud(start, maps_dir)
    config = make_config(ROOT, start.model_dump(mode="json"), detector_urls)
    config["robot"]["urdf_path"] = str(ROOT / "resources" / "fetch_ext" / "fetch ext.urdf")
    config["robot"]["costmap_path"] = str(maps_dir / "costmap.npz")
    config["planning"].update({key: str(maps_dir / name) for key, name in MAPS.items()})
    config["debug"].update(enable_debug=False, enable_visualization=False)
    env = RemoteRobotEnv(connection, start)
    with TemporaryDirectory(prefix="remote-fetch-") as directory:
        config_path = Path(directory) / "scheduler.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle)
        scheduler = build_scheduler(env, config, str(config_path), pointclouds)
        scheduler.grasp_planner.lift_height_m = 0.08
        if map_source == "canonical":
            if not len(scheduler.robot.scene.current_environment()):
                raise RuntimeError("The canonical scene map contains no usable points")
        else:
            snapshot = env.get_sensor_snapshot()
            if snapshot is None:
                raise RuntimeError("Local simulator has no head-camera observation for live depth")
            joints = dict(zip(*snapshot["joint_states"]))
            robot = scheduler.robot
            pose = robot.compute_camera_pose_from_joints(joints)
            robot.scene.update(snapshot["depth"], snapshot["intrinsics"], pose, joints)
        success, message = scheduler.grasp_anywhere(
            np.asarray(start.target_xyz, dtype=np.float32).reshape(1, 3),
            max_attempts=start.max_attempts,
            target_model_id=start.target_actor,
        )
        if env.failure is not None:
            raise env.failure
        return Finished(
            type="finished",
            run_id=start.run_id,
            planner_success=bool(success),
            planner_message=str(message),
            map_source=map_source,
        )


def run_scheduler(connection, start_json, maps_dir, detector_urls):
    start = Start.model_validate_json(start_json)
    try:
        try:
            result = _run(connection, start, maps_dir, detector_urls)
        except Exception as error:
            LOG.exception("Scheduler run %s failed", start.run_id)
            result = Error(type="error", run_id=start.run_id, message=str(error))
        connection.send_bytes(result.model_dump_json().encode())
    except (BrokenPipeError, EOFError):
        pass
    finally:
        connection.close()
