"""Run the Mac simulator and browser, or the Linux planning service."""

import argparse
import json
import logging
import os
import signal
import sys
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = logging.getLogger(__name__)


def _config(path):
    defaults = yaml.safe_load((HERE / "config.example.yaml").read_text())
    if path is not None:
        settings = yaml.safe_load(path.read_text())
        if not isinstance(settings, dict) or settings.keys() - defaults.keys():
            raise ValueError("The configuration must contain only keys from config.example.yaml")
        defaults.update(settings)
    for key in ("remote_port", "forwarded_port", "browser_port"):
        value = defaults[key]
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"{key} must be an integer from 1 to 65535")
    if defaults["forwarded_port"] == defaults["browser_port"]:
        raise ValueError("The SSH forward and browser ports must differ")
    for key in ("connect_timeout", "request_timeout", "heartbeat_timeout"):
        value = defaults[key]
        if type(value) not in (int, float) or not 0 < value <= 600:
            raise ValueError(f"{key} must be a positive number of seconds up to 600")
    return defaults


def _set_vulkan():
    if sys.platform != "darwin" or any(os.getenv(name) for name in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES")):
        return
    for prefix in (os.getenv("VULKAN_SDK"), os.getenv("CONDA_PREFIX"), sys.prefix):
        if not prefix:
            continue
        manifests = sorted((Path(prefix) / "share" / "vulkan" / "icd.d").glob("*MoltenVK*.json"))
        if manifests:
            driver = manifests[0]
            library = json.loads(driver.read_text())["ICD"]["library_path"]
            if "/" not in library:
                # Bare library names are searched relative to the loader on macOS.
                candidate = Path(prefix) / "lib" / library
                if candidate.is_file():
                    os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", str(candidate.parent))
            os.environ["VK_ICD_FILENAMES"] = str(driver)
            return


def _warm_macos_renderer():
    if sys.platform != "darwin":
        return None

    import sapien

    from experiments.grasp_demo.simulator import configure_macos_renderer

    configure_macos_renderer()
    # SAPIEN uses GLFW during Vulkan enumeration, which requires the Mac main
    # thread. Retain the rendering context while Flask workers use the simulator.
    return sapien.render.RenderSystem("cpu")


def _local(args):
    from .local.app import create_app
    from .local.session import RemoteClient
    from .local.tunnel import ssh_tunnel

    _set_vulkan()
    settings = _config(args.config)

    def terminate(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    with ExitStack() as stack:
        url = f"http://127.0.0.1:{settings['forwarded_port']}"
        reason = None
        if not args.no_ssh:
            try:
                url = stack.enter_context(ssh_tunnel(
                    settings["ssh_host"], settings["forwarded_port"],
                    settings["remote_port"], settings["connect_timeout"],
                ))
            except (OSError, RuntimeError) as error:
                reason = str(error)
                LOG.warning("Remote planning is offline. Local preview is available. %s", reason)
        client = RemoteClient(
            url, request_timeout=settings["request_timeout"],
            heartbeat_timeout=settings["heartbeat_timeout"], connection_error=reason,
        )
        app = create_app(client)
        app.extensions["macos_renderer"] = _warm_macos_renderer()
        stack.callback(app.extensions["interactive_demo"].close)
        app.run(host="127.0.0.1", port=settings["browser_port"], threaded=True, use_reloader=False)


def _service(args):
    import uvicorn

    from .local.session import MAX_MESSAGE
    from .remote.app import create_app

    settings = _config(args.config)
    detector_url = args.detector_url or settings["detector_url"]
    for url in (detector_url, args.contactdiffusion_url):
        if url is not None:
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
                raise ValueError("Detector URLs must start with http:// or https://")
    uvicorn.run(
        create_app(args.maps_dir, detector_url, args.contactdiffusion_url),
        host="127.0.0.1", port=args.port or settings["remote_port"],
        ws_max_size=MAX_MESSAGE, ws_per_message_deflate=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("local", help="Serve the local browser and simulator")
    local.add_argument("--config", type=Path)
    local.add_argument("--no-ssh", action="store_true", help="Use an existing loopback port forward")
    service = commands.add_parser("service", help="Serve remote planning and grasp detection")
    service.add_argument("--config", type=Path)
    service.add_argument("--maps-dir", type=Path)
    service.add_argument("--port", type=int, choices=range(1, 65536), metavar="PORT")
    service.add_argument("--detector-url")
    service.add_argument("--contactdiffusion-url")
    args = parser.parse_args()
    for key in ("config", "maps_dir"):
        value = getattr(args, key, None)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    os.chdir(ROOT)
    try:
        (_local if args.command == "local" else _service)(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
