"""HTTP requests and sequenced simulator dispatch over the planner connection."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit, urlunsplit

import requests
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from ..protocol.messages import Ack, Cancel, Command, Error, Finished, Heartbeat, parse_message


LOG = logging.getLogger(__name__)
MAX_MESSAGE = 64 * 1024 * 1024


class PlannerError(RuntimeError):
    """The remote planner could not complete a request."""


class RunCancelled(PlannerError):
    """The local user stopped a simulation run."""


class RemoteClient:
    def __init__(self, url, *, request_timeout=40, heartbeat_timeout=18, connection_error=None):
        self.url = url.rstrip("/")
        self.request_timeout = request_timeout
        self.heartbeat_timeout = heartbeat_timeout
        self.connection_error = connection_error

    def _request(self, method, path, *, payload=None, timeout=None):
        if self.connection_error:
            raise PlannerError(self.connection_error)
        try:
            response = requests.request(
                method, f"{self.url}{path}", json=payload,
                timeout=(3, timeout or self.request_timeout),
            )
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            raise PlannerError(f"Could not reach the planner service: {error}") from error
        if not response.ok:
            detail = data.get("detail", data.get("error")) if isinstance(data, dict) else None
            raise PlannerError(f"Planner request failed (HTTP {response.status_code}): {detail or 'invalid response'}")
        if not isinstance(data, dict):
            raise PlannerError("The planner returned an invalid response")
        return data

    def health(self):
        return self._request("GET", "/healthz", timeout=5)

    def whole_body(self, payload):
        return self._request("POST", "/v1/motion/whole-body", payload=payload)

    def ik(self, payload):
        return self._request("POST", "/v1/ik", payload=payload)

    def run(self, start, simulator, cancelled, progress=None):
        from ..protocol.codec import encode_result

        url = urlsplit(self.url)
        websocket_url = urlunsplit(("ws", url.netloc, url.path + "/v1/mobile-grasp", "", ""))
        interrupted = threading.Event()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-command")
        pending = None
        command = None
        last_command = None
        last_ack = None
        finished = False

        def execute(current):
            if cancelled.is_set() or interrupted.is_set():
                raise RunCancelled("Simulation run was cancelled")
            try:
                result = simulator.call(current.op, current.args)
                return Ack(
                    type="ack", run_id=start.run_id, seq=current.seq, ok=True,
                    result=encode_result(current.op, result),
                )
            except Exception as error:
                LOG.exception("Simulator command %s failed", current.op)
                return Ack(type="ack", run_id=start.run_id, seq=current.seq, ok=False, error=str(error))
            finally:
                if cancelled.is_set() or interrupted.is_set():
                    simulator.stop_motion()

        try:
            with connect(
                websocket_url, open_timeout=8, close_timeout=2, max_size=MAX_MESSAGE,
                compression=None, proxy=None,
            ) as connection:
                connection.send(start.model_dump_json(exclude_none=True))
                latest = time.monotonic()
                while True:
                    if cancelled.is_set():
                        connection.send(Cancel(type="cancel", run_id=start.run_id).model_dump_json())
                        raise RunCancelled("Simulation run was cancelled")
                    if pending is not None and pending.done():
                        last_ack = pending.result()
                        last_command = command
                        connection.send(last_ack.model_dump_json(exclude_none=True))
                        pending, command = None, None
                    if time.monotonic() - latest > self.heartbeat_timeout:
                        raise PlannerError("Timed out waiting for the remote scheduler")
                    try:
                        message = parse_message(connection.recv(timeout=0.2))
                    except TimeoutError:
                        continue
                    if message.run_id != start.run_id:
                        raise PlannerError("The planner returned a message for a different run")
                    latest = time.monotonic()
                    if isinstance(message, Heartbeat):
                        continue
                    if isinstance(message, Error):
                        raise PlannerError(message.message)
                    if isinstance(message, Finished):
                        if pending is not None:
                            raise PlannerError("The planner finished with a simulator command pending")
                        finished = True
                        return message
                    if not isinstance(message, Command):
                        raise PlannerError("Unexpected message from the remote scheduler")
                    if message == last_command:
                        connection.send(last_ack.model_dump_json(exclude_none=True))
                        continue
                    if command is not None:
                        if command != message:
                            raise PlannerError("The scheduler overlapped simulator commands")
                        continue
                    if message.seq != (1 if last_ack is None else last_ack.seq + 1):
                        raise PlannerError("The scheduler returned an out-of-order simulator command")
                    command = message
                    if progress is not None:
                        progress(message.op)
                    pending = executor.submit(execute, message)
        except (WebSocketException, OSError, ValueError) as error:
            raise PlannerError(f"The remote scheduler connection failed: {error}") from error
        finally:
            if not finished:
                interrupted.set()
                simulator.stop_motion()
            executor.shutdown(wait=True, cancel_futures=True)
