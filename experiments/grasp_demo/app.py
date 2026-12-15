"""Local browser frontend for the ManiSkill Fetch grasp pipeline."""

import argparse
import json
import multiprocessing
import re
import shutil
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from flask import Flask, Response, jsonify, request, send_from_directory

from .worker import DETECTORS, METHODS, make_simulator, serve


ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).with_name("web")
VIEWS = ("overview", "topdown")
MAP_SOURCES = ("auto", "canonical", "live_depth")
BUSY = ("loading", "placing", "running")
DEFAULTS = {
    "scene": "scene_7",
    "task": 0,
    "view": "overview",
    "method": "default",
    "detector": "graspnet",
    "map_source": "auto",
    "replanning": True,
    "dynamic_obstacles": False,
    "max_attempts": 5,
}
DEFAULT_DETECTOR_URLS = {
    "graspnet": "http://127.0.0.1:4003",
    "contactdiffusion": "http://127.0.0.1:4004",
}


class DemoError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class Demo:
    def __init__(self, root, run_root, detector_urls, ffmpeg, simulator_factory):
        self.root = root
        self.run_root = run_root
        self.detector_urls = detector_urls
        self.ffmpeg = ffmpeg
        self.simulator_factory = simulator_factory
        self.scenes = json.loads((root / "resources/grasp_benchmark.json").read_text())
        self.lock = Lock()
        self.connection = None
        self.process = None
        self.closed = False
        self.jpeg = None
        self.revision = 0
        self.state = {
            "phase": "idle",
            "message": "Choose a scene and load its preview.",
            "scene": None,
            "task": None,
            "view": None,
            "frame_id": None,
            "position": None,
            "run_id": None,
            "result": None,
            "replay_url": None,
        }

    def catalog(self):
        return {
            "scenes": [
                {
                    "id": scene,
                    "targets": [
                        {"id": index, "model": task["model_id"], "position": task["position"]}
                        for index, task in enumerate(data["grasp_tasks"])
                    ],
                }
                for scene, data in self.scenes.items()
            ],
            "methods": [
                {"id": name, "label": label, "has_attempts": retries}
                for name, (label, _, retries) in METHODS.items()
            ],
            "detectors": [{"id": name, "label": label} for name, label in DETECTORS.items()],
            "defaults": DEFAULTS,
        }

    def _start_worker(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=serve,
            args=(
                child, self.root, self.run_root, self.detector_urls, self.ffmpeg,
                self.simulator_factory,
            ),
            name="maniskill-demo",
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.process, self.connection = process, parent
        Thread(target=self._listen, args=(parent, process), daemon=True).start()

    def _listen(self, connection, process):
        try:
            while True:
                event = connection.recv()
                with self.lock:
                    if self.connection is not connection or self.closed:
                        break
                    self._handle_event(event)
        except (EOFError, OSError):
            pass
        finally:
            connection.close()
            process.join()
            with self.lock:
                if self.connection is connection:
                    self.connection = None
                    self.process = None
                    if not self.closed:
                        self.state.update(
                            phase="error",
                            message="The simulator worker stopped. Load a preview to try again.",
                        )

    def _handle_event(self, event):
        if "jpeg" in event:
            self.jpeg = event["jpeg"]
            self.revision += 1
            self.state["frame_id"] = self.revision
        if "position" in event:
            self.state["position"] = event["position"]
        if event.get("replay"):
            run_id = self.state["run_id"]
            self.state["replay_url"] = f"/api/runs/{run_id}/replay.mp4"
        phase = event["kind"]
        if phase == "ready":
            self.state.update(phase="ready", message="Ready to run.")
        elif phase == "placement_rejected":
            self.state.update(phase="ready", message=event["message"])
        elif phase == "progress":
            self.state["message"] = event["message"]
        elif phase == "complete":
            self.state.update(phase="complete", message="Run complete.", result=event["result"])
        elif phase == "error":
            self.state.update(phase="error", message=event["message"])

    def _send(self, action, *args):
        if self.closed:
            raise DemoError("The demo has shut down.", 503)
        if self.connection is None:
            self._start_worker()
        try:
            self.connection.send({"action": action, "args": args})
        except (BrokenPipeError, EOFError, OSError) as error:
            self.state.update(phase="error", message="The simulator worker stopped.")
            raise DemoError(self.state["message"], 503) from error

    def _require_idle(self):
        if self.state["phase"] in BUSY:
            raise DemoError("The simulator is busy.", 409)

    def _require_frame(self, data, phases=("ready",)):
        self._require_idle()
        if self.state["phase"] not in phases:
            raise DemoError("Load a preview first.", 409)
        frame_id = data.get("frame_id")
        if type(frame_id) is not int or frame_id != self.state["frame_id"]:
            raise DemoError("The preview changed. Wait for the latest frame.", 409)

    def preview(self, data):
        scene, task, view = data.get("scene"), data.get("task"), data.get("view", "overview")
        if not isinstance(scene, str) or scene not in self.scenes:
            raise DemoError("Unknown scene.")
        scene_data = self.scenes[scene]
        if type(task) is not int or not 0 <= task < len(scene_data["grasp_tasks"]):
            raise DemoError("Unknown target for this scene.")
        if view not in VIEWS:
            raise DemoError("Unknown camera view.")
        with self.lock:
            self._require_idle()
            same_target = (
                self.state["phase"] in ("ready", "complete")
                and self.state["scene"] == scene
                and self.state["task"] == task
            )
            self.state.update(
                phase="loading", message="Loading the scene…",
                scene=scene, task=task, view=view, frame_id=None,
                run_id=None, result=None, replay_url=None,
            )
            self.jpeg = None
            if same_target:
                self._send("view", view)
            else:
                self.state["position"] = None
                self._send("preview", scene, scene_data, task, view)

    def place(self, data):
        u, v = data.get("u"), data.get("v")
        if not all(type(value) in (float, int) and 0 <= value <= 1 for value in (u, v)):
            raise DemoError("Select a pixel inside the preview.")
        with self.lock:
            self._require_frame(data)
            self.state.update(phase="placing", message="Checking the clicked surface…")
            self._send("place", u, v)

    def reset(self, data):
        with self.lock:
            self._require_frame(data)
            self.state.update(phase="placing", message="Resetting the target position…")
            self._send("reset")

    def run(self, data):
        options = {
            key: data.get(key, DEFAULTS[key])
            for key in (
                "method", "detector", "map_source", "replanning",
                "dynamic_obstacles", "max_attempts",
            )
        }
        method, detector = options["method"], options["detector"]
        if not isinstance(method, str) or method not in METHODS:
            raise DemoError("Unknown planner method.")
        if not isinstance(detector, str) or detector not in DETECTORS:
            raise DemoError("Unknown grasp detector.")
        if options["map_source"] not in MAP_SOURCES:
            raise DemoError("Unknown map source.")
        if any(type(options[key]) is not bool for key in ("replanning", "dynamic_obstacles")):
            raise DemoError("Replanning and dynamic obstacles must be true or false.")
        attempts = options["max_attempts"]
        if type(attempts) is not int or not 1 <= attempts <= 10:
            raise DemoError("Retry count must be an integer from 1 to 10.")
        if not METHODS[method][2]:
            options["max_attempts"] = 1

        with self.lock:
            self._require_frame(data, phases=("ready", "complete"))
            if self.ffmpeg is None:
                raise DemoError("Install FFmpeg with libx264 to record a run.", 503)
            run_id = uuid4().hex
            spec = {
                "run_id": run_id,
                **{key: self.state[key] for key in ("scene", "task", "view", "position")},
                "options": options,
            }
            self.state.update(
                phase="running", message="Starting the grasp…",
                run_id=run_id, result=None, replay_url=None,
            )
            self._send("run", spec)

    def close(self):
        with self.lock:
            self.closed = True
            connection, process = self.connection, self.process
            if connection is not None:
                try:
                    connection.send({"action": "close", "args": ()})
                except (EOFError, OSError):
                    pass
        if process is not None:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)


def create_app(
    root=ROOT, run_root=None, detector_urls=None, ffmpeg=None, simulator_factory=make_simulator
):
    root = Path(root).resolve()
    run_root = Path(run_root or root / "results" / "grasp_demo").resolve()
    demo = Demo(
        root, run_root, detector_urls or DEFAULT_DETECTOR_URLS,
        ffmpeg or shutil.which("ffmpeg"), simulator_factory,
    )
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.extensions["grasp_demo"] = demo

    @app.errorhandler(DemoError)
    def error_response(error):
        return jsonify(error=str(error)), error.status

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/app.js")
    @app.get("/style.css")
    def static_asset():
        return send_from_directory(WEB, request.path[1:])

    @app.get("/api/catalog")
    def catalog():
        return jsonify(demo.catalog())

    @app.get("/api/state")
    def state():
        with demo.lock:
            return jsonify(demo.state)

    @app.get("/api/frame/<int:frame_id>.jpg")
    def frame(frame_id):
        with demo.lock:
            if demo.state["frame_id"] != frame_id or demo.jpeg is None:
                return jsonify(error="The frame has been replaced."), 404
            return Response(demo.jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/runs/<run_id>/replay.mp4")
    def replay(run_id):
        if re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
            return jsonify(error="Unknown run."), 404
        return send_from_directory(run_root / run_id, "replay.mp4", conditional=True)

    def perform(action):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise DemoError("Expected a JSON object.")
        action(data)
        return jsonify(accepted=True), 202

    @app.post("/api/preview")
    def preview():
        return perform(demo.preview)

    @app.post("/api/place")
    def place():
        return perform(demo.place)

    @app.post("/api/reset")
    def reset():
        return perform(demo.reset)

    @app.post("/api/run")
    def run():
        return perform(demo.run)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--graspnet-url", default=DEFAULT_DETECTOR_URLS["graspnet"])
    parser.add_argument("--contactdiffusion-url", default=DEFAULT_DETECTOR_URLS["contactdiffusion"])
    parser.add_argument("--ffmpeg", help="Path to FFmpeg, if it is outside PATH")
    args = parser.parse_args()
    app = create_app(
        ffmpeg=args.ffmpeg,
        detector_urls={"graspnet": args.graspnet_url, "contactdiffusion": args.contactdiffusion_url},
    )
    try:
        app.run(host="127.0.0.1", port=args.port, use_reloader=False)
    finally:
        app.extensions["grasp_demo"].close()


if __name__ == "__main__":
    main()
