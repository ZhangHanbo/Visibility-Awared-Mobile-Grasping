"""Local browser UI for the SSH-backed Fetch simulator."""

import json
import logging
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from experiments.grasp_demo.worker import DETECTORS, METHODS, Replay, _jpeg, make_config

from ..protocol.codec import encode_array
from ..protocol.messages import Start
from .session import PlannerError, RunCancelled


ROOT = Path(__file__).resolve().parents[3]
WEB = Path(__file__).resolve().parents[1] / "web"
SHARED_WEB = ROOT / "experiments" / "grasp_demo" / "web"
VIEWS = ("overview", "topdown")
BUSY = {"loading", "planning", "running"}
LOG = logging.getLogger(__name__)


def find_ffmpeg():
    binary = shutil.which("ffmpeg")
    if binary is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            binary = get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            pass
    if binary is None:
        raise RuntimeError("FFmpeg with libx264 is required for replay")
    return binary


def _make_simulator():
    from .simulator import LocalSimulator

    return LocalSimulator()


def _value(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {key: _value(val) for key, val in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_value(val) for val in obj]
    return obj


def _vector(value, length, name):
    try:
        coordinates = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} needs {length} finite numbers") from error
    if coordinates.shape != (length,) or not np.isfinite(coordinates).all():
        raise ValueError(f"{name} needs {length} finite numbers")
    return coordinates.tolist()


def _paths(result):
    try:
        base = np.asarray(result["base_path"], dtype=float)
        arm = np.asarray(result["arm_path"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise PlannerError("The planner returned invalid waypoints") from error
    if (
        base.ndim != 2 or base.shape[1] != 3 or arm.shape != (len(base), 8)
        or not 1 <= len(base) <= 100_000
        or not np.isfinite(base).all() or not np.isfinite(arm).all()
    ):
        raise PlannerError("The planner returned invalid or unmatched waypoints")
    return base.tolist(), arm.tolist()


class Interactive:
    def __init__(self, client, root, run_root, factory, ffmpeg):
        self.client = client
        self.factory = factory
        self.root = root
        self.run_root = run_root
        self.ffmpeg = ffmpeg
        self.scenes = json.loads((root / "resources" / "grasp_benchmark.json").read_text())
        self.lock = threading.RLock()
        self.simulator = None
        self.cancelled = threading.Event()
        self.thread = None
        self.frames = OrderedDict()
        self.revision = 0
        self.plan = None
        self.state = {
            "phase": "idle", "message": "Choose a scene and load its preview.",
            "scene": None, "task": None, "view": None, "frame_id": None,
            "position": None, "context": None, "plan": None, "result": None,
            "replay_url": None, "run_id": None,
            "can_place": False,
        }

    def catalog(self):
        return {
            "scenes": [
                {"id": scene, "targets": [
                    {"id": i, "model": task["model_id"], "position": task["position"]}
                    for i, task in enumerate(data["grasp_tasks"])
                ]}
                for scene, data in self.scenes.items()
            ],
            "methods": [
                {"id": key, "label": spec[0], "has_attempts": spec[2]}
                for key, spec in METHODS.items()
            ],
            "detectors": [{"id": key, "label": label} for key, label in DETECTORS.items()],
            "defaults": {"scene": "scene_7", "task": 0, "method": "default", "detector": "graspnet"},
        }

    def _update(self, **fields):
        with self.lock:
            self.state.update(fields)

    def _frame(self, rgb):
        jpeg = _jpeg(rgb)
        with self.lock:
            self.revision += 1
            self.frames[self.revision] = jpeg
            if len(self.frames) > 8:
                self.frames.popitem(last=False)
            self.state["frame_id"] = self.revision
        return jpeg

    def _get_simulator(self):
        if self.simulator is None:
            self.simulator = self.factory()
        return self.simulator

    def _idle(self, data=None):
        if self.state["phase"] in BUSY:
            raise RuntimeError("The simulator is busy")
        if data is not None:
            marker = data.get("frame_id")
            if self.state["scene"] is None or self.state["frame_id"] is None:
                raise RuntimeError("Load a scene preview first")
            if type(marker) is not int or marker != self.state["frame_id"]:
                raise RuntimeError("The preview changed. Retry with the latest frame")

    def _clear_plan(self):
        self.plan = None
        self.state["plan"] = None

    def _start(self, job, phase, message, *, recovery="error"):
        self.state.update(phase=phase, message=message)
        self.cancelled.clear()

        def run():
            try:
                job()
            except RunCancelled:
                self._update(phase="ready", message="Run cancelled.")
            except Exception as error:
                if self.cancelled.is_set():
                    self._update(phase="ready", message="Run cancelled.")
                    return
                LOG.exception("Interactive demo job failed")
                replacement = getattr(error, "preview_rgb", None)
                if replacement is not None:
                    self._frame(replacement)
                message = str(error) or type(error).__name__
                self._update(phase=recovery, message=message)

        self.thread = threading.Thread(target=run, name="interactive-simulator", daemon=True)
        self.thread.start()

    def _summary(self):
        snapshot = dict(self._get_simulator().motion_snapshot())
        snapshot.pop("obstacle_points", None)
        gripper = np.asarray(snapshot["world_from_gripper"], dtype=float)
        snapshot["goal_xyz"] = gripper[:3, 3].tolist()
        snapshot["goal_xyzw"] = Rotation.from_matrix(gripper[:3, :3]).as_quat().tolist()
        return _value(snapshot)

    def _ready(self, frame, position=None):
        self._frame(frame)
        fields = {"phase": "ready", "message": "Scene ready.", "context": self._summary(), "can_place": True}
        if position is not None:
            fields["position"] = _value(position)
        self._update(**fields)

    def preview(self, data):
        scene, task = data.get("scene"), data.get("task")
        view = data.get("view", "overview")
        if not isinstance(scene, str) or scene not in self.scenes:
            raise ValueError("Select a known scene")
        scene_data = self.scenes[scene]
        if type(task) is not int or not 0 <= task < len(scene_data["grasp_tasks"]):
            raise ValueError("Select a target from that scene")
        if view not in VIEWS:
            raise ValueError("Select overview or top-down")
        with self.lock:
            self._idle()
            same_scene = (
                self.state["scene"] == scene and self.state["task"] == task
                and self.state["can_place"] and self.state["phase"] != "error"
            )
            self._clear_plan()
            self.state.update(scene=scene, task=task, view=view, frame_id=None,
                              result=None, replay_url=None, context=None, can_place=False)
            self.frames.clear()
            if not same_scene:
                self.state["position"] = None

            def job():
                simulator = self._get_simulator()
                if same_scene:
                    self._ready(simulator.set_view(view))
                else:
                    frame = simulator.preview(scene, scene_data, task, view)
                    self._ready(frame, scene_data["grasp_tasks"][task]["position"])

            self._start(job, "loading", "Loading the local scene…")

    def place(self, data):
        u, v = data.get("u"), data.get("v")
        if not all(type(x) in (int, float) and 0 <= x <= 1 for x in (u, v)):
            raise ValueError("Select a pixel in the scene image")
        with self.lock:
            self._idle(data)
            if not self.state["can_place"]:
                raise RuntimeError("Reload the scene preview before placing the target")
            self._clear_plan()

            def job():
                frame, position = self._get_simulator().place(u, v)
                self._ready(frame, position)

            self._start(job, "loading", "Placing the target…", recovery="ready")

    def reset(self, data):
        with self.lock:
            self._idle(data)
            if not self.state["can_place"]:
                raise RuntimeError("Reload the scene preview before resetting the target")
            self._clear_plan()
            scene, task = self.state["scene"], self.state["task"]
            position = self.scenes[scene]["grasp_tasks"][task]["position"]
            self._start(
                lambda: self._ready(self._get_simulator().reset_placement(), position),
                "loading", "Resetting the target…",
            )

    def cancel(self):
        with self.lock:
            if self.state["phase"] != "running":
                raise RuntimeError("There is no running motion")
            self.cancelled.set()
            self.state["message"] = "Stopping local motion…"
        self._get_simulator().stop_motion()

    def _record(self, run_id, job):
        self._update(can_place=False)
        directory = self.run_root / run_id
        directory.mkdir(parents=True, exist_ok=False)
        replay = Replay(self.ffmpeg or find_ffmpeg(), directory)
        stop = threading.Event()
        capture_errors = []

        def capture():
            next_frame = time.monotonic()
            while not stop.is_set():
                try:
                    replay.add(self._frame(self._get_simulator().capture_frame()))
                except Exception as error:
                    capture_errors.append(str(error))
                    return
                next_frame = max(next_frame + 0.125, time.monotonic())
                stop.wait(max(0.0, next_frame - time.monotonic()))

        thread = threading.Thread(target=capture, name="interactive-replay", daemon=True)
        thread.start()
        result = {}
        try:
            result = job()
        except Exception as error:
            result = {"success": False, "error": str(error)}
            raise
        finally:
            stop.set()
            thread.join()
            replay_error = replay.finish()
            if replay_error or capture_errors:
                result["replay_error"] = replay_error or capture_errors[0]
            (directory / "result.json").write_text(json.dumps(_value(result), indent=2) + "\n")
            self._update(
                result=_value(result),
                replay_url=f"/api/runs/{run_id}/replay.mp4" if replay.path.is_file() else None,
            )

    def grasp(self, data):
        method, detector = data.get("method", "default"), data.get("detector", "graspnet")
        if not isinstance(method, str) or method not in METHODS:
            raise ValueError("Select a supported planner method")
        if not isinstance(detector, str) or detector not in DETECTORS:
            raise ValueError("Select a supported detector")
        options = {
            "method": method,
            "detector": detector,
            "replanning": data.get("replanning", True),
            "dynamic_obstacles": data.get("dynamic_obstacles", False),
            "max_attempts": data.get("max_attempts", 5) if METHODS[method][2] else 1,
        }
        map_source = data.get("map_source", "auto")
        if map_source not in ("auto", "canonical", "live_depth"):
            raise ValueError("Select a supported map source")
        if any(type(options[key]) is not bool for key in ("replanning", "dynamic_obstacles")):
            raise ValueError("Replanning and dynamic obstacles must be booleans")
        attempts = options["max_attempts"]
        if type(attempts) is not int or not 1 <= attempts <= 10:
            raise ValueError("The attempt count must be an integer from 1 to 10")
        with self.lock:
            self._idle(data)
            self._clear_plan()
            run_id = uuid4().hex
            self.state.update(run_id=run_id, replay_url=None, result=None)

            def job():
                if self.cancelled.is_set():
                    raise RunCancelled("Simulation run was cancelled")
                capabilities = self.client.health().get("capabilities", {})
                scheduler = capabilities.get("scheduler", {})
                if not scheduler.get("ready"):
                    raise PlannerError(scheduler.get("reason") or "The remote scheduler is unavailable")
                if self.cancelled.is_set():
                    raise RunCancelled("Simulation run was cancelled")
                simulator = self._get_simulator()
                cfg = make_config(self.root, options, {
                    "graspnet": "http://127.0.0.1:4003",
                    "contactdiffusion": "http://127.0.0.1:4004",
                })
                identity = simulator.prepare_run(cfg, map_source=map_source)
                start = Start(type="start", version=1, run_id=run_id, **identity, **options)

                def trial():
                    outcome = self.client.run(start, simulator, self.cancelled)
                    if self.cancelled.is_set():
                        raise RunCancelled("Simulation run was cancelled")
                    return simulator.finish_run(
                        outcome.planner_success, outcome.planner_message, map_source=outcome.map_source,
                    )

                try:
                    self._update(message="Running the remote scheduler…")
                    self._record(run_id, trial)
                except Exception:
                    simulator.stop_motion()
                    raise
                self._update(phase="complete", message="Grasp run finished.", context=self._summary())

            self._start(job, "running", "Checking the remote scheduler…", recovery="ready")

    def _planning_context(self):
        context = self._get_simulator().planning_context()
        points = np.asarray(context["obstacle_points"], dtype=np.float32)
        obstacles = [{"points": encode_array(points).model_dump(mode="json"), "radius_m": 0.02}] if len(points) else []
        return context, obstacles

    def _plan_remote(self, context, obstacles, goal_base, goal_arm):
        result = self.client.whole_body({
            "start_base": _value(context["base_config"]), "start_arm": _value(context["arm_joints"]),
            "goal_base": goal_base, "goal_arm": goal_arm, "obstacles": obstacles, "planner": "rrtc",
        })
        if result.get("status") == "no_path":
            return None
        if result.get("status") != "planned":
            raise PlannerError("The remote service returned an unknown planning status")
        return _paths(result)

    def plan_motion(self, data):
        goal_base = _vector(data.get("goal_base"), 3, "Base goal")
        goal_arm = _vector(data.get("goal_arm"), 8, "Torso and arm goal")
        self._plan_job(data, "whole_body", goal_base, goal_arm)

    def solve_ik(self, data):
        goal_xyz = _vector(data.get("goal_xyz"), 3, "Gripper target XYZ")
        goal_xyzw = _vector(data.get("goal_xyzw"), 4, "Gripper target XYZW quaternion")
        if not np.isclose(np.linalg.norm(goal_xyzw), 1.0, atol=1e-3):
            raise ValueError("The gripper quaternion must have unit norm")
        self._plan_job(data, "ik", goal_xyz, goal_xyzw)

    def _plan_job(self, data, mode, goal, orientation):
        with self.lock:
            self._idle(data)
            self._clear_plan()

            def job():
                context, obstacles = self._planning_context()
                expected = {key: val for key, val in context.items() if key != "obstacle_points"}
                if mode == "ik":
                    result = self.client.ik({
                        "goal_xyz": goal, "goal_xyzw": orientation,
                        "base": _value(context["base_config"]), "seed_arm": _value(context["arm_joints"]),
                        "obstacles": obstacles,
                    })
                    if result.get("status") == "no_solution":
                        self._update(phase="ready", message="No collision-free IK solution.")
                        return
                    if result.get("status") != "solved":
                        raise PlannerError("The remote service returned an unknown IK status")
                    arm_goal = _vector(result.get("arm"), 8, "IK solution")
                    base_goal = _value(context["base_config"])
                else:
                    base_goal, arm_goal = goal, orientation
                paths = self._plan_remote(context, obstacles, base_goal, arm_goal)
                if paths is None:
                    message = "IK found a solution, but no collision-free path could reach it." if mode == "ik" else "No collision-free path."
                    fields = {"plan": {"kind": "ik", "arm_goal": arm_goal}} if mode == "ik" else {}
                    self._update(phase="ready", message=message, **fields)
                    return
                base_path, arm_path = paths
                plan_id = uuid4().hex
                sample = np.unique(np.linspace(0, len(base_path) - 1, min(len(base_path), 80), dtype=int))
                with self.lock:
                    self.plan = (plan_id, base_path, arm_path, expected)
                    self.state.update(
                        phase="ready", message="Plan ready. Select Execute to move the simulator.",
                        plan={"id": plan_id, "kind": mode, "waypoints": len(base_path),
                              "base_path": [base_path[i] for i in sample], "arm_goal": arm_goal},
                    )

            self._start(job, "planning", "Waiting for the remote planner…", recovery="ready")

    def execute(self, data):
        with self.lock:
            self._idle(data)
            if self.plan is None or data.get("plan_id") != self.plan[0]:
                raise RuntimeError("Plan again before executing")
            _, base_path, arm_path, expected = self.plan
            self._clear_plan()
            run_id = uuid4().hex
            self.state.update(run_id=run_id, replay_url=None, result=None)

            def job():
                def motion():
                    success = self._get_simulator().execute_plan(
                        base_path, arm_path, expected_state=expected, cancelled=self.cancelled,
                    )
                    if self.cancelled.is_set():
                        raise RunCancelled("Simulation run was cancelled")
                    return {"success": bool(success), "waypoints": len(base_path), "kind": "trajectory"}

                self._record(run_id, motion)
                self._update(phase="complete", message="Trajectory execution finished.", context=self._summary())

            self._start(job, "running", "Executing the local trajectory…", recovery="ready")

    def close(self):
        self.cancelled.set()
        if self.simulator is not None:
            self.simulator.stop_motion()
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.simulator is not None and (self.thread is None or not self.thread.is_alive()):
            self.simulator.close()


def create_app(client, *, root=ROOT, run_root=None, factory=_make_simulator, ffmpeg=None):
    root = Path(root).resolve()
    run_root = Path(run_root or root / "results" / "grasp_demo" / "interactive").resolve()
    demo = Interactive(client, root, run_root, factory, ffmpeg)
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.extensions["interactive_demo"] = demo

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/assets/<name>")
    def assets(name):
        if name not in {"app.js", "style.css"}:
            return jsonify(error="Unknown asset"), 404
        return send_from_directory(WEB, name)

    @app.get("/assets/shared.css")
    def shared():
        return send_from_directory(SHARED_WEB, "style.css")

    @app.get("/api/catalog")
    def catalog():
        return jsonify(demo.catalog())

    @app.get("/api/state")
    def state():
        with demo.lock:
            return jsonify(demo.state)

    @app.get("/api/remote-health")
    def health():
        try:
            return jsonify(client.health())
        except PlannerError as error:
            return jsonify(status="offline", reason=str(error)), 503

    @app.get("/api/frame/<int:revision>.jpg")
    def image(revision):
        with demo.lock:
            frame = demo.frames.get(revision)
            if frame is None:
                return jsonify(error="Frame has been replaced"), 404
            return Response(frame, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/runs/<run>/replay.mp4")
    def replay(run):
        if len(run) != 32 or any(char not in "0123456789abcdef" for char in run):
            return jsonify(error="Unknown run"), 404
        return send_from_directory(run_root / run, "replay.mp4", conditional=True)

    actions = {
        "preview": demo.preview, "place": demo.place, "reset": demo.reset, "run": demo.grasp,
        "motion/whole-body": demo.plan_motion, "ik": demo.solve_ik, "execute": demo.execute,
    }

    @app.post("/api/<path:action>")
    def action_request(action):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Expected a JSON object"), 400
        try:
            if action == "cancel":
                demo.cancel()
            elif action in actions:
                actions[action](data)
            else:
                return jsonify(error="Unknown action"), 404
        except (ValueError, ValidationError) as error:
            return jsonify(error=str(error)), 400
        except RuntimeError as error:
            return jsonify(error=str(error)), 409
        return jsonify(accepted=True), 202

    return app
