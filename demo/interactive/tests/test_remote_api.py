"""Exercise the planner HTTP/WS boundary without requiring the native C++ libraries."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from demo.interactive.protocol.messages import Command, Finished, Start, parse_message
from demo.interactive.remote import app as remote
from demo.interactive.remote.scheduler_session import MAPS


def _native_ready():
    return {"planner": {"ready": True}, "ik": {"ready": True}}


def _plan(request):
    return {
        "status": "planned",
        "base_path": [request["start_base"], request["goal_base"]],
        "arm_path": [request["start_arm"], request["goal_arm"]],
        "stats": {"planning_iterations": 1},
    }


def _scheduler(pipe, data, maps_dir, detector_urls):
    start = Start.model_validate_json(data)
    with pipe:
        request = Command(type="command", run_id=start.run_id, seq=1, op="get_base_pose", args={})
        pipe.send_bytes(request.model_dump_json().encode())
        ack = parse_message(pipe.recv_bytes())
        success = ack.ok and ack.result == [0.0, 0.0, 0.0]
        reply = Finished(
            type="finished", run_id=start.run_id, planner_success=success,
            planner_message="completed", map_source="live_depth",
        )
        pipe.send_bytes(reply.model_dump_json().encode())


def _scheduler_two_commands(pipe, data, maps_dir, detector_urls):
    start = Start.model_validate_json(data)
    with pipe:
        for sequence in (1, 2):
            command = Command(run_id=start.run_id, seq=sequence, op="get_base_pose", args={})
            pipe.send_bytes(command.model_dump_json().encode())
            pipe.recv_bytes()


def _start():
    return {
        "type": "start", "version": 1, "run_id": str(uuid4()), "scene_id": "scene_0",
        "task_id": 0, "target_actor": "ycb_target", "target_xyz": [1, 2, 3],
        "method": "default", "detector": "graspnet", "max_attempts": 1,
        "replanning": True, "dynamic_obstacles": False,
        "base_joint_names": ["base_x", "base_y", "base_theta"],
        "base_qpos_offset": [0, 0, 0], "target_segmentation_id": 1,
    }


def _motion():
    return {
        "start_base": [0, 0, 0], "goal_base": [1, 0, 0],
        "start_arm": [0] * 8, "goal_arm": [0] * 8, "obstacles": [],
    }


class RemoteAppTests(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.maps = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.object(remote.planner, "check_native", _native_ready))
        self.stack.enter_context(patch.object(remote.planner, "whole_body", _plan))
        self.stack.enter_context(patch.object(remote, "run_scheduler", _scheduler))
        self.stack.enter_context(
            patch.object(remote, "_detector_health", return_value={"ready": True})
        )
        self.client = self.stack.enter_context(TestClient(remote.create_app(maps_dir=self.maps)))

    def test_independent_planner_without_scheduler_maps(self):
        health = self.client.get("/healthz").json()["capabilities"]
        self.assertTrue(health["planner"]["ready"])
        self.assertFalse(health["scheduler"]["ready"])
        response = self.client.post("/v1/motion/whole-body", json=_motion())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["base_path"], [[0, 0, 0], [1, 0, 0]])

    def test_sends_heartbeat_and_relays_commands_and_acks(self):
        for name in MAPS.values():
            (self.maps / name).touch()
        start = _start()
        with self.client.websocket_connect("/v1/mobile-grasp") as ws:
            ws.send_json(start)
            self.assertEqual(ws.receive_json()["type"], "heartbeat")
            command = ws.receive_json()
            self.assertEqual(command["op"], "get_base_pose")
            busy = self.client.post("/v1/motion/whole-body", json=_motion())
            self.assertEqual(busy.status_code, 409)
            ws.send_json({
                "type": "ack", "run_id": start["run_id"], "seq": command["seq"],
                "ok": True, "result": [0, 0, 0],
            })
            finished = ws.receive_json()
            self.assertEqual(finished["type"], "finished")
            self.assertTrue(finished["planner_success"])
            self.assertEqual(finished["map_source"], "live_depth")

    def test_rejects_duplicate_acknowledgement_and_allows_the_next_request(self):
        for name in MAPS.values():
            (self.maps / name).touch()
        start = _start()
        ack = {
            "type": "ack", "run_id": start["run_id"], "seq": 1,
            "ok": True, "result": [0, 0, 0],
        }
        with patch.object(remote, "run_scheduler", _scheduler_two_commands):
            with self.client.websocket_connect("/v1/mobile-grasp") as ws:
                ws.send_json(start)
                self.assertEqual(ws.receive_json()["type"], "heartbeat")
                self.assertEqual(ws.receive_json()["seq"], 1)
                ws.send_json(ack)
                self.assertEqual(ws.receive_json()["seq"], 2)
                ws.send_json(ack)
                error = ws.receive_json()
                self.assertEqual(error["type"], "error")
                self.assertIn("Unexpected simulator acknowledgement", error["message"])
        self.assertEqual(self.client.post("/v1/motion/whole-body", json=_motion()).status_code, 200)

    def test_rejects_malformed_ik_request(self):
        response = self.client.post("/v1/ik", json={"base": [0, 0]})
        self.assertEqual(response.status_code, 422)

    def test_forwards_graspnet_point_cloud_and_checks_pose_alignment(self):
        payload = {
            "detector": "graspnet", "input_mode": "point_cloud",
            "full_pc": [[0, 0, 1]], "segment_pc": [[0, 0, 1]],
        }
        with patch.object(remote.requests, "post") as post:
            upstream = post.return_value
            upstream.json.return_value = {
                "pred_grasps_cam": [[
                    [1, 0, 0, 0], [0, 1, 0, 0],
                    [0, 0, 1, 1], [0, 0, 0, 1],
                ]],
                "scores": [0.8],
                "contact_pts": [[0, 0, 1]],
            }
            response = self.client.post("/v1/grasp-detection", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["scores"], [0.8])
            self.assertTrue(post.call_args.args[0].endswith("/sample_grasp_with_context"))
            self.assertEqual(set(post.call_args.kwargs["json"]), {"full_pc", "segment_pc"})

            upstream.json.return_value["scores"] = []
            response = self.client.post("/v1/grasp-detection", json=payload)
            self.assertEqual(response.status_code, 502)
