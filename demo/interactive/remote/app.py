"""FastAPI endpoints for the native Fetch planner and simulator command relay."""

import asyncio
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from demo.interactive.protocol.messages import (
    Ack,
    Cancel,
    Command,
    Error,
    Finished,
    GraspDetectionRequest,
    GraspDetectionResponse,
    Heartbeat,
    IKRequest,
    IKResponse,
    Start,
    WholeBodyRequest,
    WholeBodyResponse,
    parse_message,
)

from . import planner
from .scheduler_session import ROOT, missing_scheduler_maps, run_scheduler

LOG = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 5
START_TIMEOUT_SECONDS = 10


def _detector_health(url):
    if not url:
        return {"ready": False, "reason": "Detector URL is not configured"}
    try:
        response = requests.get(f"{url.rstrip('/')}/healthz", timeout=(2, 2))
        response.raise_for_status()
        state = response.json()
        if not isinstance(state, dict) or state.get("status") != "ok":
            reason = state.get("error") if isinstance(state, dict) else None
            return {"ready": False, "reason": reason or "Detector is still loading"}
        return {"ready": True}
    except (requests.RequestException, ValueError) as error:
        return {"ready": False, "reason": str(error)}


def _detect(url, request):
    payload = request.model_dump(mode="json", exclude_none=True)
    payload.pop("detector")
    mode = payload.pop("input_mode")
    if mode == "rgbd":
        payload["K"] = np.asarray(payload["K"]).reshape(9).tolist()
    endpoint = "sample_grasp" if mode == "rgbd" else "sample_grasp_with_context"
    try:
        timeout = 120 if request.detector == "contactdiffusion" else 30
        response = requests.post(
            f"{url.rstrip('/')}/{endpoint}", json=payload, timeout=(3, timeout)
        )
        result = response.json()
        response.raise_for_status()
    except requests.Timeout as error:
        raise HTTPException(504, "Grasp detector timed out") from error
    except (requests.RequestException, ValueError) as error:
        raise HTTPException(502, f"Grasp detector failed: {error}") from error
    try:
        poses = np.asarray(result["pred_grasps_cam"], dtype=float).reshape(-1, 4, 4)
        return GraspDetectionResponse(
            pred_grasps_cam=poses.tolist(),
            scores=result["scores"],
            contact_pts=result.get("contact_pts"),
        ).model_dump(exclude_none=True)
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(502, "Grasp detector returned an invalid response") from error


def _stop_process(process):
    process.join(timeout=0.25)
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()
    process.close()


async def _relay(websocket, context, start, maps_dir, urls):
    parent, child = context.Pipe()
    process = context.Process(
        target=run_scheduler,
        args=(child, start.model_dump_json(), maps_dir, urls),
        name="fetch-scheduler",
        daemon=True,
    )
    receiver = None
    started = False
    loop = asyncio.get_running_loop()
    try:
        process.start()
        started = True
        child.close()
        receiver = asyncio.create_task(websocket.receive_text())
        heartbeat = Heartbeat(type="heartbeat", run_id=start.run_id).model_dump_json()
        next_heartbeat = loop.time()
        last_sequence = 0
        outstanding = None
        while True:
            if loop.time() >= next_heartbeat:
                await websocket.send_text(heartbeat)
                next_heartbeat = loop.time() + HEARTBEAT_SECONDS

            if receiver.done():
                message = parse_message(receiver.result())
                if message.run_id != start.run_id:
                    raise ValueError("Message belongs to a different simulator run")
                if isinstance(message, Cancel):
                    return
                if not isinstance(message, Ack) or message.seq != outstanding:
                    raise ValueError("Unexpected simulator acknowledgement")
                await asyncio.to_thread(parent.send_bytes, message.model_dump_json().encode())
                outstanding = None
                receiver = asyncio.create_task(websocket.receive_text())

            if parent.poll():
                try:
                    raw = await asyncio.to_thread(parent.recv_bytes)
                except EOFError as error:
                    raise RuntimeError("Native scheduler closed without returning a result") from error
                message = parse_message(raw)
                if message.run_id != start.run_id:
                    raise RuntimeError("Scheduler returned the wrong run ID")
                if isinstance(message, (Error, Finished)):
                    await websocket.send_text(raw.decode())
                    return
                if (
                    not isinstance(message, Command)
                    or outstanding is not None
                    or message.seq != last_sequence + 1
                ):
                    raise RuntimeError("Scheduler sent an invalid simulator command")
                outstanding = last_sequence = message.seq
                await websocket.send_text(raw.decode())
            elif not process.is_alive():
                raise RuntimeError(f"Native scheduler exited (code {process.exitcode})")

            await asyncio.wait((receiver,), timeout=0.05)
    finally:
        if receiver is not None:
            receiver.cancel()
            with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await receiver
        parent.close()
        child.close()
        if started:
            await asyncio.to_thread(_stop_process, process)


def create_app(
    maps_dir=None,
    detector_url="http://127.0.0.1:4003",
    contactdiffusion_url=None,
):
    maps_dir = Path(maps_dir or ROOT / "resources").expanduser().resolve()
    urls = {"graspnet": detector_url, "contactdiffusion": contactdiffusion_url}
    context = multiprocessing.get_context("spawn")

    @asynccontextmanager
    async def lifespan(app):
        app.state.native_gate = asyncio.Lock()
        app.state.native_pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
        loop = asyncio.get_running_loop()
        try:
            try:
                app.state.native_status = await loop.run_in_executor(
                    app.state.native_pool, planner.check_native
                )
            except Exception as error:
                LOG.exception("Could not start the native planner process")
                failed = {"ready": False, "reason": str(error)}
                app.state.native_status = {"planner": failed, "ik": failed}
            yield
        finally:
            await asyncio.to_thread(app.state.native_pool.shutdown, cancel_futures=True)

    app = FastAPI(title="Visibility-aware Fetch planner", lifespan=lifespan)

    def scheduler_health():
        missing = missing_scheduler_maps(maps_dir)
        if missing:
            return {"ready": False, "reason": f"Missing scheduler maps in {maps_dir}: {', '.join(missing)}"}
        return app.state.native_status["ik"]

    async def run_native(key, operation, request):
        health = app.state.native_status[key]
        if not health["ready"]:
            raise HTTPException(503, health["reason"])
        if app.state.native_gate.locked():
            raise HTTPException(409, "The native planner is busy")
        async with app.state.native_gate:
            loop = asyncio.get_running_loop()
            try:
                future = loop.run_in_executor(
                    app.state.native_pool, operation, request.model_dump(mode="json")
                )
                try:
                    return await asyncio.shield(future)
                except asyncio.CancelledError:
                    with suppress(Exception):
                        await future
                    raise
            except BrokenProcessPool as error:
                LOG.exception("Native planner worker exited")
                await asyncio.to_thread(app.state.native_pool.shutdown, cancel_futures=True)
                app.state.native_pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
                raise HTTPException(500, "The native worker exited during the request") from error
            except Exception as error:
                LOG.exception("Native %s request failed", key)
                raise HTTPException(500, f"Native {key} failed: {error}") from error

    @app.get("/healthz")
    async def healthz():
        detector_states = await asyncio.gather(
            *(asyncio.to_thread(_detector_health, url) for url in urls.values())
        )
        detectors = dict(zip(urls, detector_states))
        detector = dict(
            next((status for status in detectors.values() if status["ready"]), detectors["graspnet"])
        )
        detector["backends"] = detectors
        capabilities = {
            **app.state.native_status,
            "detector": detector,
            "scheduler": scheduler_health(),
        }
        return {
            "status": "ok" if all(status["ready"] for status in capabilities.values()) else "degraded",
            "capabilities": capabilities,
        }

    @app.post("/v1/motion/whole-body", response_model=WholeBodyResponse)
    async def whole_body(request: WholeBodyRequest):
        return await run_native("planner", planner.whole_body, request)

    @app.post("/v1/ik", response_model=IKResponse)
    async def inverse_kinematics(request: IKRequest):
        return await run_native("ik", planner.inverse_kinematics, request)

    @app.post(
        "/v1/grasp-detection", response_model=GraspDetectionResponse, response_model_exclude_none=True
    )
    def grasp_detection(request: GraspDetectionRequest):
        url = urls[request.detector]
        if not url:
            raise HTTPException(503, "Selected detector is not configured")
        return _detect(url, request)

    @app.websocket("/v1/mobile-grasp")
    async def mobile_grasp(websocket: WebSocket):
        await websocket.accept()
        start = None
        try:
            first = parse_message(
                await asyncio.wait_for(websocket.receive_text(), timeout=START_TIMEOUT_SECONDS)
            )
            if not isinstance(first, Start):
                raise ValueError("First simulator message must start the run")
            start = first
            state = scheduler_health()
            if not state["ready"]:
                raise RuntimeError(state["reason"])
            if app.state.native_gate.locked():
                raise RuntimeError("The native planner is busy")
            async with app.state.native_gate:
                detector = await asyncio.to_thread(_detector_health, urls[start.detector])
                if not detector["ready"]:
                    raise RuntimeError(detector["reason"])
                await _relay(websocket, context, start, maps_dir, urls)
        except WebSocketDisconnect:
            return
        except Exception as error:
            if start is None:
                await websocket.close(code=1008, reason="Invalid or missing start message")
                return
            LOG.warning("Simulator run %s ended: %s", start.run_id, error)
            message = Error(type="error", run_id=start.run_id, message=str(error) or type(error).__name__)
            with suppress(WebSocketDisconnect, RuntimeError):
                await websocket.send_text(message.model_dump_json())
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.close()

    return app
