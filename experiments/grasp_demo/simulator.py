"""Local ManiSkill preview, target placement, and grasp execution."""

import threading
import time
from dataclasses import dataclass
from sys import platform

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .placement import PlacementError, resolve_placement


@dataclass
class _Preview:
    rgb: np.ndarray
    depth_m: np.ndarray
    instance_ids: np.ndarray
    intrinsics: np.ndarray
    world_from_camera: np.ndarray


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _single(value, dimensions):
    array = _numpy(value)
    return array[0] if array.ndim == dimensions + 1 else array


def _camera_to_world(extrinsic):
    camera_from_world = _single(extrinsic, 2)
    if camera_from_world.shape == (3, 4):
        camera_from_world = np.vstack((camera_from_world, [0, 0, 0, 1]))
    return np.linalg.inv(camera_from_world)


def configure_macos_renderer():
    if platform == "darwin":
        import sapien

        # ReplicaCAD needs a larger descriptor pool than the SAPIEN defaults.
        sapien.render.set_global_config(max_num_materials=8192, max_num_textures=8192)


class Simulator:
    def __init__(self, width=960, height=720, fps=8):
        self._size = (width, height)
        self._frame_interval = 1.0 / fps
        self._env = None
        self._scene_data = None
        self._scene_id = None
        self._task_id = None
        self._actors = []
        self._position = None
        self._preview = None
        self._view = "overview"

    def preview(self, scene_id, scene_data, task_id, view="overview"):
        """Render the selected benchmark layout with the target at its stock pose."""
        self._check_view(view)
        if type(task_id) is not int or not 0 <= task_id < len(scene_data["grasp_tasks"]):
            raise ValueError("Select a target from this scene.")
        self._scene_id, self._scene_data, self._task_id = scene_id, scene_data, task_id
        self._position = None
        self._view = view
        return self._restore_preview()

    def set_view(self, view):
        """Render a different camera angle without changing the selected placement."""
        self._check_view(view)
        self._require_selection()
        self._view = view
        if self._preview is None:
            return self._restore_preview()
        return self._refresh_preview()

    def place(self, u, v):
        """Move the target onto the visible surface at a normalized preview click."""
        self._require_selection()
        if self._preview is None:
            raise PlacementError("Refresh the scene preview before placing the target.")
        frame = self._preview
        with self._env._env_lock:
            vertices, rotation, blocked_ids, occupied = self._placement_geometry()
        position = resolve_placement(
            frame.depth_m,
            frame.instance_ids,
            frame.intrinsics,
            frame.world_from_camera,
            (u, v),
            vertices,
            rotation,
            blocked_instance_ids=blocked_ids,
            occupied_bounds=occupied,
        )
        try:
            settled = self._reset(position)
            rgb = self._refresh_preview()
        except PlacementError as error:
            error.preview_rgb = self._restore_preview()
            raise
        self._position = position
        return rgb, settled.tolist()

    def reset_placement(self):
        """Restore the selected target to its benchmark pose."""
        self._require_selection()
        self._position = None
        return self._restore_preview()

    def run(self, config_path, max_attempts, on_frame, map_source="auto"):
        """Run a fresh, monitored grasp while publishing third-person and head RGB."""
        from grasp_anywhere.benchmark.maniskill_task import (
            build_scheduler,
            canonical_map_path,
            configure_benchmark,
            run_grasp_trial,
        )

        self._require_selection()
        if map_source not in {"auto", "canonical", "live_depth"}:
            raise ValueError("Select auto, canonical, or live depth for the scene map.")
        with open(config_path, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        map_path = canonical_map_path(self._scene_data)
        canonical_available = map_path is not None and map_path.is_file()
        if map_source == "auto":
            map_source = "canonical" if canonical_available else "live_depth"
        if map_source == "canonical" and not canonical_available:
            raise FileNotFoundError(f"Canonical scene map is missing: {map_path}")
        if (
            map_source == "live_depth"
            and config.get("environment", {}).get("scene_mode") == "static"
        ):
            raise ValueError("Live depth requires a scene mode that uses camera observations.")

        task = self._scene_data["grasp_tasks"][self._task_id]
        position = self._reset(self._position)
        self._set_camera()
        configure_benchmark(self._env, config, task)
        static_pcd_paths = [str(map_path)] if map_source == "canonical" else []
        scheduler = build_scheduler(self._env, config, config_path, static_pcd_paths)
        if map_source == "canonical" and not len(scheduler.robot.scene.current_environment()):
            raise RuntimeError(f"Canonical scene map contains no usable points: {map_path}")
        if map_source == "live_depth":
            self._initialize_live_depth(scheduler.robot)

        on_frame(self._run_frame())
        stop = threading.Event()
        frame_errors = []

        def publish_frames():
            next_frame = time.monotonic() + self._frame_interval
            while not stop.wait(max(0.0, next_frame - time.monotonic())):
                try:
                    on_frame(self._run_frame())
                except Exception as error:
                    frame_errors.append(error)
                    return
                next_frame = max(next_frame + self._frame_interval, time.monotonic())

        recorder = threading.Thread(target=publish_frames, name="grasp-demo-frames", daemon=True)
        recorder.start()
        try:
            result, _ = run_grasp_trial(
                self._env,
                scheduler,
                config,
                self._task_id,
                task["model_id"],
                position,
                self._actors[self._task_id].name,
                max_attempts=max_attempts,
            )
        finally:
            stop.set()
            recorder.join()
        if frame_errors:
            raise RuntimeError("Could not render live grasp frames.") from frame_errors[0]
        on_frame(self._run_frame())
        result.update(scene_id=self._scene_id, map_source=map_source)
        return result

    def close(self):
        """Release the simulation and invalidate cached frames."""
        env, self._env = self._env, None
        self._actors = []
        self._preview = None
        self._scene_data = None
        if env is not None:
            env.close()

    @staticmethod
    def _check_view(view):
        if view not in {"overview", "topdown"}:
            raise ValueError("Select overview or top-down view.")

    def _require_selection(self):
        if self._scene_data is None:
            raise ValueError("Select a scene and target first.")

    def _restore_preview(self):
        self._reset(self._position)
        return self._refresh_preview()

    def _reset(self, position):
        from grasp_anywhere.benchmark.maniskill_task import reset_scene, scene_seed

        self._preview = None
        if self._env is None:
            self._env = self._make_env()
        self._env.benchmark_manager.enabled = False
        self._actors = reset_scene(
            self._env,
            scene_seed(self._scene_id, self._scene_data),
            self._scene_data["grasp_tasks"],
            self._task_id,
            position,
        )
        return self._settle_target(position)

    def _make_env(self):
        configure_macos_renderer()
        from grasp_anywhere.envs.maniskill.maniskill_env_mpc import ManiSkillEnv

        return ManiSkillEnv(
            env_id="ReplicaCAD_SceneManipulation-v1",
            robot_uids="fetch",
            render_mode="rgb_array",
            render_camera_size=self._size,
        )

    def _settle_target(self, requested):
        actor = self._actors[self._task_id]
        deadline = time.monotonic() + 3.0
        stable_checks = 0
        time.sleep(0.15)
        while True:
            self._env.raise_if_background_failed()
            with self._env._env_lock:
                static = bool(_numpy(actor.is_static()).item())
                pose = actor.pose
            stable_checks = stable_checks + 1 if static else 0
            if stable_checks >= 3 or time.monotonic() >= deadline:
                break
            time.sleep(0.07)
        position = _numpy(pose.p).reshape(3).copy()
        if not np.isfinite(position).all():
            raise RuntimeError("The simulator returned a nonfinite target pose.")
        if requested is None:
            if stable_checks < 3:
                raise RuntimeError("The benchmark target did not settle at its stock pose.")
            return position

        quaternion = _numpy(pose.q).reshape(4)
        expected = self._stock_orientation()
        alignment = abs(quaternion @ expected) / np.linalg.norm(expected)
        if (
            stable_checks < 3
            or np.linalg.norm(position - requested) > 0.05
            or alignment < np.cos(np.deg2rad(25) / 2)
        ):
            raise PlacementError(
                "The target did not settle at that point. Choose a stable surface away from edges."
            )
        return position

    def _stock_orientation(self):
        task = self._scene_data["grasp_tasks"][self._task_id]
        return np.asarray(task["orientation"], dtype=np.float32).reshape(-1, 4)[0]

    def _set_camera(self):
        from mani_skill.utils.sapien_utils import look_at

        tasks = self._scene_data["grasp_tasks"]
        positions = np.asarray(
            [np.asarray(task["position"]).reshape(-1, 3)[0] for task in tasks]
        )
        with self._env._env_lock:
            scene = self._env.env.unwrapped.scene
            camera = scene.human_render_cameras["render_camera"]
            robot_xyz = _numpy(self._env.agent.robot.pose.p).reshape(3)
            target_xyz = _numpy(self._actors[self._task_id].pose.p).reshape(3)
            positions = np.vstack((positions, robot_xyz, target_xyz))
            low, high = positions.min(axis=0), positions.max(axis=0)
            center = (low + high) / 2
            fov = camera.config.fov or 1.0
            width, height = self._size
            span = max((high[0] - low[0]) * height / width, high[1] - low[1], 1.5)
            radius = 0.66 * span / np.tan(fov / 2) + 1.0
            if self._view == "topdown":
                pose = look_at(center + [0, 0, radius], center, up=(0, 1, 0))
            else:
                pose = look_at(center + radius * np.array([0.65, -0.55, 0.90]), center)
            camera.camera.set_local_pose(pose.sp)

    def _capture(self, preview=False):
        self._env.raise_if_background_failed()
        with self._env._env_lock:
            scene = self._env.env.unwrapped.scene
            camera = scene.human_render_cameras["render_camera"]
            scene.update_render()
            camera.capture()
            images = camera.get_obs(depth=preview, position=False, segmentation=preview)
            rgb = _single(images["rgb"], 3)[..., :3].astype(np.uint8, copy=True)
            if not preview:
                return rgb
            shape = rgb.shape[:2]
            depth = _numpy(images["depth"]).reshape(shape).astype(np.float32) * 0.001
            instances = _numpy(images["segmentation"]).reshape(shape).copy()
            params = camera.get_params()
            intrinsics = _single(params["intrinsic_cv"], 2).copy()
            world_from_camera = _camera_to_world(params["extrinsic_cv"])
            selected = int(_numpy(self._actors[self._task_id].per_scene_id).item())
            mask = instances == selected
            interior = np.zeros_like(mask)
            interior[1:-1, 1:-1] = (
                mask[1:-1, 1:-1]
                & mask[:-2, 1:-1] & mask[2:, 1:-1]
                & mask[1:-1, :-2] & mask[1:-1, 2:]
            )
            rgb[mask & ~interior] = (81, 223, 170)
            return _Preview(rgb, depth, instances, intrinsics, world_from_camera)

    def _refresh_preview(self):
        self._set_camera()
        self._preview = self._capture(preview=True)
        return self._preview.rgb

    def _placement_geometry(self):
        import sapien

        target = self._actors[self._task_id]
        mesh = target.get_first_collision_mesh(to_world_frame=False)
        if mesh is None:
            raise PlacementError("The target has no collision geometry for placement.")
        rotation = sapien.Pose(q=self._stock_orientation()).to_transformation_matrix()[:3, :3]
        robot = self._env.agent.robot
        blocked = {int(_numpy(actor.per_scene_id).item()) for actor in self._actors}
        blocked.update(int(_numpy(link.per_scene_id).item()) for link in robot.links)
        other_actors = [actor for index, actor in enumerate(self._actors) if index != self._task_id]
        occupied = []
        for actor in [*other_actors, robot]:
            other_mesh = actor.get_first_collision_mesh(to_world_frame=True)
            if other_mesh is not None:
                occupied.append(np.asarray(other_mesh.bounds))
        return np.asarray(mesh.vertices), rotation, blocked, occupied

    def _initialize_live_depth(self, robot):
        snapshot = self._env.get_sensor_snapshot()
        if snapshot is None:
            raise RuntimeError("The simulator has no head-camera observation for live depth.")
        joints = dict(zip(*snapshot["joint_states"]))
        robot.scene.update(
            snapshot["depth"], snapshot["intrinsics"],
            robot.compute_camera_pose_from_joints(joints), joints,
        )

    def _run_frame(self):
        rgb = self._capture()
        raw_head = self._env.get_rgb()
        if raw_head is None:
            return rgb
        scene_image = Image.fromarray(rgb)
        head_image = Image.fromarray(_numpy(raw_head)[..., :3])
        head_image.thumbnail((rgb.shape[1] // 3, rgb.shape[0] // 3))
        x, y = scene_image.width - head_image.width - 12, 12
        scene_image.paste(head_image, (x, y))
        draw = ImageDraw.Draw(scene_image)
        label_bottom = y + head_image.height
        draw.rectangle((x, label_bottom - 19, x + 88, label_bottom), fill=(12, 17, 23))
        draw.text((x + 6, y + head_image.height - 16), "Head camera", fill=(245, 248, 251))
        return np.asarray(scene_image)
