import threading
import unittest
from collections import deque
from unittest.mock import patch
from uuid import uuid4

from demo.interactive.protocol.messages import Ack, Cancel, Command, Finished, Start, parse_message
from demo.interactive.tests.test_protocol import start_options

try:
    from demo.interactive.local.session import PlannerError, RemoteClient, RunCancelled
except ModuleNotFoundError as error:
    if error.name not in {"requests", "websockets"}:
        raise
    raise unittest.SkipTest("Install the local demo environment to test the WebSocket client") from error


class FakeSimulator:
    def __init__(self, result=True, block=False):
        self.commands = []
        self.stops = 0
        self.result = result
        self.started = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()

    def call(self, operation, arguments):
        self.commands.append((operation, arguments))
        self.started.set()
        if not self.release.wait(2):
            raise RuntimeError("Test simulator was not released")
        return self.result

    def stop_motion(self):
        self.stops += 1
        self.release.set()


class FakeWebSocket:
    def __init__(self, incoming=(), on_send=None, on_receive=None):
        self.incoming = deque(incoming)
        self.outgoing = []
        self.on_send = on_send
        self.on_receive = on_receive
        self.wait = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def send(self, raw):
        message = parse_message(raw)
        self.outgoing.append(message)
        if self.on_send is not None:
            self.on_send(self, message)

    def recv(self, timeout):
        if self.on_receive is not None:
            self.on_receive(self)
        if not self.incoming:
            self.wait.wait(min(0.01, timeout))
            raise TimeoutError()
        message = self.incoming.popleft()
        if isinstance(message, Exception):
            raise message
        return message.model_dump_json()


class LocalSessionTests(unittest.TestCase):
    def setUp(self):
        self.start = Start(**start_options())
        self.client = RemoteClient("http://127.0.0.1:18769", heartbeat_timeout=0.5)
        self.cancelled = threading.Event()

    def command(self, *, seq=1, run_id=None):
        return Command(
            run_id=run_id or self.start.run_id,
            seq=seq,
            op="start_whole_body_motion",
            args={"arm_path": [[0.3] + [0.0] * 7], "base_configs": [[0.0, 0.0, 0.0]]},
        )

    def finished(self):
        return Finished(run_id=self.start.run_id, planner_success=True, planner_message="Lifted", map_source="live_depth")

    def run_client(self, socket, simulator):
        with patch("demo.interactive.local.session.connect", return_value=socket) as connect:
            try:
                return self.client.run(self.start, simulator, self.cancelled)
            finally:
                self.assertEqual(connect.call_args.args[0], "ws://127.0.0.1:18769/v1/mobile-grasp")
                self.assertEqual(socket.outgoing[0], self.start)

    def test_duplicate_command_reuses_ack_without_moving_twice(self):
        simulator = FakeSimulator()
        command = self.command()

        def on_send(socket, message):
            if isinstance(message, Ack):
                acknowledgements = [entry for entry in socket.outgoing if isinstance(entry, Ack)]
                socket.incoming.append(command if len(acknowledgements) == 1 else self.finished())

        socket = FakeWebSocket([command], on_send=on_send)
        result = self.run_client(socket, simulator)
        self.assertEqual(result, self.finished())
        self.assertEqual(simulator.commands, [(command.op, command.args)])
        self.assertEqual(simulator.stops, 0)
        self.assertEqual(socket.outgoing[1:], [Ack(run_id=self.start.run_id, seq=1, ok=True, result=True)] * 2)

    def test_inflight_duplicate_is_not_queued_for_execution(self):
        simulator = FakeSimulator(block=True)
        command = self.command()

        def on_receive(socket):
            if len(socket.incoming) == 1 and socket.incoming[0] == command:
                self.assertTrue(simulator.started.wait(0.5))
                simulator.release.set()

        def on_send(socket, message):
            if isinstance(message, Ack):
                socket.incoming.append(self.finished())

        socket = FakeWebSocket([command, command], on_send=on_send, on_receive=on_receive)
        self.assertEqual(self.run_client(socket, simulator), self.finished())
        self.assertEqual(len(simulator.commands), 1)

    def test_stale_run_and_out_of_order_sequence_do_not_move(self):
        cases = (
            (self.command(run_id=uuid4().hex), "different run"),
            (self.command(seq=2), "out-of-order"),
        )
        for message, error in cases:
            with self.subTest(error=error):
                simulator = FakeSimulator()
                with self.assertRaisesRegex(PlannerError, error):
                    self.run_client(FakeWebSocket([message]), simulator)
                self.assertEqual(simulator.commands, [])
                self.assertEqual(simulator.stops, 1)

    def test_old_sequence_is_not_replayed_after_acknowledging_a_later_one(self):
        simulator = FakeSimulator()
        command = self.command()
        next_command = Command(run_id=self.start.run_id, seq=2, op="is_motion_done")

        def on_send(socket, message):
            if isinstance(message, Ack):
                socket.incoming.append(next_command if message.seq == 1 else command)

        socket = FakeWebSocket([command], on_send=on_send)
        with self.assertRaisesRegex(PlannerError, "out-of-order"):
            self.run_client(socket, simulator)
        self.assertEqual(simulator.commands, [(command.op, command.args), (next_command.op, next_command.args)])
        self.assertEqual(simulator.stops, 1)

    def test_user_cancel_stops_active_command_and_sends_cancel(self):
        simulator = FakeSimulator(block=True)

        def on_receive(socket):
            if simulator.started.is_set():
                self.cancelled.set()

        socket = FakeWebSocket([self.command()], on_receive=on_receive)
        with self.assertRaisesRegex(RunCancelled, "cancelled"):
            self.run_client(socket, simulator)
        self.assertEqual(len(simulator.commands), 1)
        self.assertGreaterEqual(simulator.stops, 1)
        self.assertEqual(socket.outgoing[1:], [Cancel(run_id=self.start.run_id)])

    def test_connection_loss_stops_active_motion(self):
        simulator = FakeSimulator(block=True)

        def on_receive(socket):
            if simulator.started.is_set():
                socket.incoming.append(OSError("tunnel disconnected"))

        socket = FakeWebSocket([self.command()], on_receive=on_receive)
        with self.assertRaisesRegex(PlannerError, "tunnel disconnected"):
            self.run_client(socket, simulator)
        self.assertEqual(len(simulator.commands), 1)
        self.assertGreaterEqual(simulator.stops, 1)


if __name__ == "__main__":
    unittest.main()
