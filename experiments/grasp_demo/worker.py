"""Simulator process and replay recording for the browser demo."""

import json
import logging
import os
import subprocess
from io import BytesIO
from threading import Lock
from urllib.error import URLError
from urllib.request import urlopen

import yaml
from PIL import Image


METHODS = {
    "default": ("Visibility-aware", "maniskill_fetch.yaml", True),
    "sequential": ("Sequential", "maniskill_fetch_baseline_sequential_scheduler.yaml", False),
    "nav_manip": ("Navigation then manipulation", "maniskill_fetch_baseline_nav_manip.yaml", False),
    "nav_prepose": ("Navigation and pre-pose", "maniskill_fetch_nav_prepose.yaml", False),
    "closed_loop": ("Closed-loop", "maniskill_fetch_closed_loop.yaml", True),
    "no_velocity": ("Visibility-aware without velocity", "maniskill_fetch_baseline_no_velocity.yaml", True),
}
DETECTORS = {"graspnet": "Contact-GraspNet", "contactdiffusion": "ContactDiffusion"}
FRAME_RATE = 8
LOGGER = logging.getLogger(__name__)


def make_simulator():
    from .simulator import Simulator

    return Simulator()


def _jpeg(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def _read_yaml(path):
    with path.open() as handle:
        return yaml.safe_load(handle)


def make_config(root, options, detector_urls):
    directory = root / "grasp_anywhere" / "configs"
    config = _read_yaml(directory / METHODS[options["method"]][1])
    config["planning"]["enable_replanning"] = options["replanning"]
    config["debug"].update(render_mode="rgb_array", enable_visualization=False)
    if options["dynamic_obstacles"]:
        config["benchmark"] = _read_yaml(directory / "maniskill_fetch_dynamic_easy.yaml")[
            "benchmark"
        ]
    else:
        config.setdefault("benchmark", {})["enable_dynamic_challenges"] = False

    services = config["services"]
    services.pop("contactdiffusion_url", None)
    detector = options["detector"]
    key = "graspnet_url" if detector == "graspnet" else "contactdiffusion_url"
    services[key] = detector_urls[detector]
    return config


def check_detector(url):
    try:
        with urlopen(f"{url.rstrip('/')}/healthz", timeout=30) as response:
            state = json.load(response)
    except (URLError, OSError, ValueError) as error:
        raise RuntimeError(f"Cannot reach the selected detector at {url}/healthz") from error
    if not isinstance(state, dict) or state.get("status") != "ok":
        detail = state.get("error", "the model is still loading") if isinstance(state, dict) else "invalid health response"
        raise RuntimeError(f"Selected detector is unavailable: {detail}")


class Replay:
    def __init__(self, ffmpeg, directory):
        self.path = directory / "replay.mp4"
        self.partial = directory / "replay.partial.mp4"
        self.log = directory / "ffmpeg.log"
        self.error = None
        with self.log.open("wb") as stderr:
            self.process = subprocess.Popen(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-f", "image2pipe", "-framerate", str(FRAME_RATE),
                    "-c:v", "mjpeg", "-i", "pipe:0",
                    "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart",
                    "-y", str(self.partial),
                ],
                stdin=subprocess.PIPE,
                stderr=stderr,
            )

    def add(self, jpeg):
        if self.error is None:
            try:
                self.process.stdin.write(jpeg)
            except OSError:
                self.error = f"Video encoding failed. See {self.log.name}."

    def finish(self):
        try:
            self.process.stdin.close()
        except OSError:
            self.error = f"Video encoding failed. See {self.log.name}."
        try:
            status = self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            status = self.process.wait()
        if status or not self.partial.is_file():
            self.error = self.error or f"Video encoding failed. See {self.log.name}."
        if self.error:
            self.partial.unlink(missing_ok=True)
        else:
            self.partial.replace(self.path)
        return self.error


def _run(simulator, spec, root, run_root, detector_urls, ffmpeg, send):
    options = spec["options"]
    directory = run_root / spec["run_id"]
    directory.mkdir(parents=True, exist_ok=False)
    config = make_config(root, options, detector_urls)
    config_path = directory / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    (directory / "request.json").write_text(json.dumps(spec, indent=2))

    send(kind="progress", message=f"Checking {DETECTORS[options['detector']]}…")
    check_detector(detector_urls[options["detector"]])
    replay = Replay(ffmpeg, directory)
    send(kind="progress", message="Preparing the grasp…")
    received_frames = False

    def frame(rgb):
        nonlocal received_frames
        jpeg = _jpeg(rgb)
        replay.add(jpeg)
        send(kind="frame", jpeg=jpeg)
        if not received_frames:
            received_frames = True
            send(kind="progress", message="Running the grasp…")

    try:
        result = simulator.run(
            str(config_path),
            options["max_attempts"],
            frame,
            map_source=options["map_source"],
        )
    except Exception as error:
        (directory / "result.json").write_text(json.dumps({"error": str(error)}, indent=2))
        raise
    finally:
        replay_error = replay.finish()
    if replay_error:
        result["replay_error"] = replay_error
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    send(kind="complete", result=result, replay=replay.path.is_file())


def serve(connection, root, run_root, detector_urls, ffmpeg, simulator_factory):
    """Execute commands serially. Only this process owns ManiSkill objects."""
    os.chdir(root)
    simulator = None
    catalog_position = None
    send_lock = Lock()

    def send(**event):
        with send_lock:
            connection.send(event)

    try:
        while True:
            command = connection.recv()
            action, args = command["action"], command["args"]
            if action == "close":
                break
            try:
                if simulator is None:
                    simulator = simulator_factory()
                if action == "preview":
                    scene, scene_data, task, view = args
                    rgb = simulator.preview(scene, scene_data, task, view)
                    catalog_position = list(scene_data["grasp_tasks"][task]["position"])
                    send(kind="ready", jpeg=_jpeg(rgb), position=catalog_position)
                elif action == "view":
                    send(kind="ready", jpeg=_jpeg(simulator.set_view(*args)))
                elif action == "place":
                    try:
                        rgb, position = simulator.place(*args)
                    except ValueError as error:
                        event = dict(kind="placement_rejected", message=str(error))
                        replacement = getattr(error, "preview_rgb", None)
                        if replacement is not None:
                            event["jpeg"] = _jpeg(replacement)
                        send(**event)
                    else:
                        send(kind="ready", jpeg=_jpeg(rgb), position=list(map(float, position)))
                elif action == "reset":
                    rgb = simulator.reset_placement()
                    send(kind="ready", jpeg=_jpeg(rgb), position=catalog_position)
                elif action == "run":
                    _run(simulator, args[0], root, run_root, detector_urls, ffmpeg, send)
            except Exception as error:
                LOGGER.exception("Grasp demo %s failed", action)
                archives = run_root / args[0]["run_id"] if action == "run" else None
                if archives is not None and archives.is_dir():
                    error_path = archives / "result.json"
                    if not error_path.exists():
                        error_path.write_text(json.dumps({"error": str(error)}, indent=2))
                message = str(error) or type(error).__name__
                if isinstance(error, ModuleNotFoundError):
                    message = (
                        f"Missing simulator dependency {error.name}. "
                        "Launch the demo with Pixi on the Linux NVIDIA host."
                    )
                send(
                    kind="error",
                    message=message,
                    replay=archives is not None and (archives / "replay.mp4").is_file(),
                )
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if simulator is not None:
            simulator.close()
        connection.close()
