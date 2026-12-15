"""Own a single loopback SSH forward to the planner."""

import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager


@contextmanager
def ssh_tunnel(host, local_port, remote_port, timeout):
    if not isinstance(host, str) or not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("ssh_host must name a host or alias in your SSH configuration")
    for port in (local_port, remote_port):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("SSH ports must be integers in [1, 65535]")

    with tempfile.TemporaryFile(mode="w+b") as diagnostics:
        command = [
            "ssh", "-NT",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "UpdateHostKeys=no",
            "-o", f"ConnectTimeout={max(1, int(timeout))}",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            host,
        ]
        try:
            with socket.create_connection(("127.0.0.1", local_port), timeout=0.2):
                raise RuntimeError(f"Port {local_port} is already in use. Select a free forwarded_port.")
        except ConnectionRefusedError:
            pass
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stderr=diagnostics)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    diagnostics.seek(0)
                    detail = diagnostics.read(4096).decode(errors="replace").strip()
                    raise RuntimeError(f"SSH forwarding failed: {detail or 'ssh exited'}")
                try:
                    with socket.create_connection(("127.0.0.1", local_port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError(f"SSH forwarding did not start within {timeout:g} seconds")
            yield f"http://127.0.0.1:{local_port}"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
