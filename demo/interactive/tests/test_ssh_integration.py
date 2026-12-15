"""Opt-in live checks against a deployed planner through its loopback SSH forward.

Set GRASP_DEMO_SSH_HOST to the configured SSH alias. Optional overrides are
GRASP_DEMO_REMOTE_PORT, GRASP_DEMO_FORWARDED_PORT, and
GRASP_DEMO_DETECTOR_FIXTURE, a JSON file containing a calibrated RGB-D request.
"""

import json
import os
import socket
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from demo.interactive.protocol.codec import encode_array
from demo.interactive.protocol.messages import (
    GraspDetectionRequest,
    GraspDetectionResponse,
    IKRequest,
    IKResponse,
    WholeBodyRequest,
    WholeBodyResponse,
)


SSH_HOST = os.environ.get("GRASP_DEMO_SSH_HOST")
URDF = Path(__file__).resolve().parents[3] / "resources" / "fetch_ext" / "fetch ext.urdf"
# The arm used by the vendored Fetch whole-body planning example.
TUCK = (0.296, 1.325, 1.398, -0.229, 1.717, -0.001, 1.66, 0.008)


def _port(name, default):
    value = os.environ.get(name)
    return int(value) if value is not None else default


def _available_loopback_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def _world_from_gripper(base, arm):
    """Build a deterministic reachable IK target from the same URDF as TRAC-IK."""
    from scipy.spatial.transform import Rotation

    link = "gripper_link"
    by_child = {joint.find("child").get("link"): joint for joint in ElementTree.parse(URDF).getroot().findall("joint")}
    chain = []
    while link != "base_link":
        joint = by_child[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", base[2]).as_matrix()
    pose[:2, 3] = base[:2]
    positions = iter(arm)
    for joint in reversed(chain):
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        pose = pose @ transform
        joint_type = joint.get("type")
        if joint_type != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            motion = axis * next(positions)
            if joint_type == "prismatic":
                pose[:3, 3] += pose[:3, :3] @ motion
            else:
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(motion).as_matrix()
    return pose


@unittest.skipUnless(SSH_HOST, "Set GRASP_DEMO_SSH_HOST to run real planner checks over SSH")
class SSHIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from demo.interactive.local.session import RemoteClient
        from demo.interactive.local.tunnel import ssh_tunnel

        forwarded = _port("GRASP_DEMO_FORWARDED_PORT", None)
        if forwarded is None:
            forwarded = _available_loopback_port()
        url = cls.enterClassContext(ssh_tunnel(SSH_HOST, forwarded, _port("GRASP_DEMO_REMOTE_PORT", 8769), 10))
        cls.client = RemoteClient(url, request_timeout=45)

    def test_health_reports_real_planner_and_detector_capabilities(self):
        health = self.client.health()
        self.assertIn(health["status"], ("ok", "degraded"), health)
        for name in ("planner", "ik", "detector"):
            with self.subTest(capability=name):
                self.assertTrue(health["capabilities"][name]["ready"], health)
        scheduler = health["capabilities"]["scheduler"]
        if not scheduler["ready"]:
            self.assertRegex(scheduler["reason"], r"(capability|reachability|torso)_map\.pkl")

    def test_native_ik_recovers_deterministic_reachable_end_effector_goal(self):
        from scipy.spatial.transform import Rotation

        base = (0.13, -0.07, 0.21)
        target = _world_from_gripper(base, TUCK)
        request = IKRequest(
            goal_xyz=target[:3, 3].tolist(),
            goal_xyzw=Rotation.from_matrix(target[:3, :3]).as_quat().tolist(),
            base=base,
            seed_arm=TUCK,
        )
        result = IKResponse.model_validate(self.client.ik(request.model_dump(mode="json")))
        self.assertEqual(result.status, "solved", result)
        np.testing.assert_allclose(_world_from_gripper(base, result.arm), target, atol=1e-3)

        unreachable = request.model_copy(update={"goal_xyz": (0.0, 0.0, 5.0)})
        no_solution = IKResponse.model_validate(self.client.ik(unreachable.model_dump(mode="json")))
        self.assertEqual(no_solution.status, "no_solution")

    def test_native_whole_body_plan_returns_synchronized_waypoints(self):
        points = np.array([[2.0, 2.0, 0.5], [2.1, 2.0, 0.5], [2.2, 2.0, 0.55]], dtype=np.float32)
        request = WholeBodyRequest(
            start_base=(0.0, 0.0, 0.0),
            start_arm=TUCK,
            goal_base=(0.18, 0.0, 0.0),
            goal_arm=(TUCK[0] + 0.015, *TUCK[1:]),
            obstacles=[{"points": encode_array(points), "radius_m": 0.03}],
        )
        result = WholeBodyResponse.model_validate(self.client.whole_body(request.model_dump(mode="json")))
        self.assertEqual(result.status, "planned", result)
        self.assertGreaterEqual(len(result.base_path), 2)
        self.assertEqual(len(result.base_path), len(result.arm_path))
        np.testing.assert_allclose(result.base_path[0], request.start_base, atol=0.035)
        np.testing.assert_allclose(result.base_path[-1], request.goal_base, atol=0.035)
        np.testing.assert_allclose(result.arm_path[0], request.start_arm, atol=0.035)
        np.testing.assert_allclose(result.arm_path[-1], request.goal_arm, atol=0.035)
        blocked = request.model_dump(mode="json")
        blocked["obstacles"] = [{
            "points": encode_array(np.array([[0.18, 0.0, 0.20]], dtype=np.float32)).model_dump(mode="json"),
            "radius_m": 0.3,
        }]
        self.assertEqual(WholeBodyResponse.model_validate(self.client.whole_body(blocked)).status, "no_path")

    def test_detector_fixture_produces_real_aligned_predictions(self):
        fixture = os.environ.get("GRASP_DEMO_DETECTOR_FIXTURE")
        if not fixture:
            self.skipTest("Set GRASP_DEMO_DETECTOR_FIXTURE to exercise real model inference")
        payload = json.loads(Path(fixture).read_text(encoding="utf-8"))
        input_data = GraspDetectionRequest.model_validate({"detector": "graspnet", "input_mode": "rgbd", **payload})
        result = self.client._request(
            "POST", "/v1/grasp-detection", payload=input_data.model_dump(mode="json", exclude_none=True),
        )
        prediction = GraspDetectionResponse.model_validate(result)
        self.assertGreater(len(prediction.pred_grasps_cam), 0, "Fixture should contain a graspable target")


if __name__ == "__main__":
    unittest.main()
