import json
import os
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
import yaml

from experiments.grasp_demo.app import ROOT, create_app
from experiments.grasp_demo.worker import make_config


class DemoFixtureSimulator:
    def preview(self, scene, scene_data, task, view):
        self.position = scene_data["grasp_tasks"][task]["position"]
        return self.set_view(view)

    def set_view(self, view):
        return np.full((48, 64, 3), 75 if view == "topdown" else 110, dtype=np.uint8)

    def place(self, u, v):
        if u < 0.1:
            raise ValueError("Click an unobstructed support.")
        return self.set_view("overview"), [u, v, 0.85]

    def reset_placement(self):
        return self.set_view("overview")

    def run(self, config_path, max_attempts, on_frame, map_source):
        for tone in (100, 120, 150):
            on_frame(np.full((48, 64, 3), tone, dtype=np.uint8))
        return {
            "success": False,
            "hold_success": False,
            "collision_detected": False,
            "failure_reason": "grasping_failure",
            "planner_success": True,
            "planner_message": f"{max_attempts} allowed attempts",
            "map_source": map_source,
        }

    def close(self):
        pass


@pytest.fixture
def detector_url():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def wait_for_phase(client, phase, after=None):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = client.get("/api/state").json
        if state["phase"] == phase and (after is None or state["frame_id"] != after):
            return state
        if state["phase"] == "error":
            pytest.fail(state["message"])
        time.sleep(0.02)
    pytest.fail(f"Expected {phase}. Last state was {state}")


def test_catalog_and_effective_method_config(tmp_path, detector_url):
    app = create_app(run_root=tmp_path)
    client = app.test_client()
    catalog = client.get("/api/catalog").json
    assert client.get("/").status_code == 200
    assert client.get("/app.js").status_code == 200
    assert len(catalog["scenes"]) == 20
    scene = next(scene for scene in catalog["scenes"] if scene["id"] == "scene_7")
    assert scene["targets"][0]["model"] == "012_strawberry"
    assert len({target["id"] for target in scene["targets"]}) == 20
    assert len({target["model"] for target in scene["targets"]}) < 20
    assert client.post("/api/preview", json={"scene": "scene_7", "task": True}).status_code == 400
    assert client.post("/api/run", json={"frame_id": 1}).status_code == 409

    options = dict(
        method="no_velocity", detector="contactdiffusion", replanning=False, dynamic_obstacles=True
    )
    config = make_config(ROOT, options, {"contactdiffusion": detector_url})
    assert config["planning"]["scheduler_type"] == "default"
    assert not config["planning"]["enable_replanning"]
    assert config["gaze"]["velocity_weight"] == 0
    assert config["gaze"]["type"] == "finean"
    assert config["benchmark"]["enable_dynamic_challenges"]
    assert config["services"]["contactdiffusion_url"] == detector_url


def test_preview_placement_and_worker_replay(tmp_path, detector_url):
    ffmpeg = os.environ.get("GRASP_DEMO_TEST_FFMPEG") or shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg with libx264 is needed for the replay integration test")
    app = create_app(
        run_root=tmp_path,
        detector_urls={"graspnet": detector_url},
        ffmpeg=ffmpeg,
        simulator_factory=DemoFixtureSimulator,
    )
    client = app.test_client()
    try:
        scene = {"scene": "scene_7", "task": 0, "view": "overview"}
        assert client.post("/api/preview", json=scene).status_code == 202
        preview = wait_for_phase(client, "ready")
        old_frame = preview["frame_id"]
        assert client.get(f"/api/frame/{old_frame}.jpg").mimetype == "image/jpeg"
        assert client.post(
            "/api/place", json={"frame_id": old_frame - 1, "u": 0.5, "v": 0.5}
        ).status_code == 409
        assert client.post(
            "/api/place", json={"frame_id": old_frame, "u": 0.03, "v": 0.5}
        ).status_code == 202
        rejected = wait_for_phase(client, "ready")
        assert rejected["frame_id"] == old_frame
        assert rejected["message"] == "Click an unobstructed support."

        assert client.post(
            "/api/place", json={"frame_id": old_frame, "u": 0.4, "v": 0.5}
        ).status_code == 202
        placed = wait_for_phase(client, "ready", after=old_frame)
        assert placed["position"] == [0.4, 0.5, 0.85]
        assert client.get(f"/api/frame/{old_frame}.jpg").status_code == 404
        assert client.post("/api/preview", json={**scene, "view": "topdown"}).status_code == 202
        adjusted = wait_for_phase(client, "ready")
        assert adjusted["position"] == placed["position"]
        options = {
            "frame_id": adjusted["frame_id"],
            "method": "sequential",
            "map_source": "live_depth",
        }
        assert client.post("/api/run", json=options).status_code == 202
        assert client.post("/api/run", json=options).status_code == 409
        finished = wait_for_phase(client, "complete")
        assert not finished["result"]["success"]
        assert finished["result"]["planner_success"]
        assert finished["result"]["planner_message"] == "1 allowed attempts"
        assert client.get(finished["replay_url"]).data[4:8] == b"ftyp"
        directory = Path(tmp_path, finished["run_id"])
        assert json.loads((directory / "request.json").read_text())["position"] == placed["position"]
        assert yaml.safe_load((directory / "config.yaml").read_text())["planning"]["scheduler_type"] == "sequential"
    finally:
        app.extensions["grasp_demo"].close()
