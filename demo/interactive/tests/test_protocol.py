import base64
import json
import unittest
from io import BytesIO
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from pydantic import ValidationError

from demo.interactive.protocol.codec import decode_array, decode_result, encode_array, encode_result, json_value
from demo.interactive.protocol.messages import (
    Ack,
    ArrayPacket,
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


RUN_ID = uuid4().hex
ARM = [0.0] * 8
BASE = [0.0, 0.0, 0.0]


def start_options():
    return dict(
        run_id=RUN_ID,
        scene_id="scene_7",
        task_id=1,
        target_actor="ycb_mug",
        target_xyz=[0.1, 0.2, 0.3],
        method="default",
        detector="graspnet",
        max_attempts=5,
        replanning=True,
        dynamic_obstacles=False,
        base_joint_names=["x_joint", "y_joint", "yaw_joint"],
        base_qpos_offset=[-1, 0, 0],
        target_segmentation_id=4,
    )


class ArrayCodecTests(unittest.TestCase):
    def test_lossless_arrays_preserve_shape_and_numeric_values(self):
        source = np.arange(120, dtype=">f4").reshape(6, 20)[::2, ::2]
        for array in (source, np.asfortranarray(source), np.empty((0, 3), dtype=np.float32)):
            with self.subTest(shape=array.shape, dtype=array.dtype):
                packet = encode_array(array)
                result = decode_array(packet.model_dump(mode="json"), dtype=np.float32, shape=(None, array.shape[1]))
                self.assertEqual(result.dtype, np.dtype("<f4"))
                self.assertTrue(result.flags.c_contiguous)
                np.testing.assert_array_equal(array, result)

    def test_reject_dtype_size_and_nonfinite_input(self):
        for array in (np.array([None], dtype=object), np.array([np.nan]), np.empty((1024, 1025))):
            with self.subTest(shape=array.shape, dtype=array.dtype), self.assertRaises(ValueError):
                encode_array(array)
        with self.assertRaises(ValidationError):
            ArrayPacket(dtype="<f8", shape=(1024, 1025), data="AAAA")

    def test_decode_rejects_malformed_or_forged_data_before_loading(self):
        packet = encode_array(np.ones((3, 3), dtype=np.float32)).model_dump(mode="json")
        blob = base64.b64decode(packet["data"])
        with patch("demo.interactive.protocol.codec.np.load", side_effect=AssertionError("must not load")):
            for update in (
                {"data": "@not-valid"},
                {"data": base64.b64encode(blob[:-1]).decode("ascii")},
                {"data": base64.b64encode(blob + b"x").decode("ascii")},
                {"shape": [9]},
                {"dtype": "<i4"},
            ):
                with self.subTest(update=update.keys()), self.assertRaises(ValueError):
                    decode_array(packet | update)

    def test_decode_rejects_pickled_object_and_nonfinite_blobs(self):
        template = encode_array(np.array([1.0])).model_dump(mode="json")
        for values in (np.array([None], dtype=object), np.array([np.inf])):
            stream = BytesIO()
            np.save(stream, values, allow_pickle=values.dtype.kind == "O")
            with self.subTest(dtype=values.dtype), self.assertRaises(ValueError):
                decode_array(template | {"data": base64.b64encode(stream.getvalue()).decode("ascii")})

    def test_declared_array_spec_can_be_checked_by_caller(self):
        packet = encode_array(np.zeros((2, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "expected dtype"):
            decode_array(packet, dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "expected shape"):
            decode_array(packet, shape=(None, 2))


class MessageTests(unittest.TestCase):
    def test_roundtrip_by_message_type(self):
        cases = [
            Start(**start_options()),
            Command(run_id=RUN_ID, seq=7, op="is_motion_done"),
            Ack(run_id=RUN_ID, seq=7, ok=True, result=False),
            Ack(run_id=RUN_ID, seq=8, ok=False, error="Simulator disconnected"),
            Heartbeat(run_id=RUN_ID),
            Cancel(run_id=RUN_ID),
            Finished(run_id=RUN_ID, planner_success=True, planner_message="Lifted", map_source="live_depth"),
            Error(run_id=RUN_ID, message="Detector unavailable"),
        ]
        for message in cases:
            with self.subTest(kind=message.type):
                self.assertEqual(parse_message(message.model_dump_json().encode("utf-8")), message)

    def test_reject_bad_versions_and_ids(self):
        for version in (0, 2, True, 1.0, "1"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                parse_message(json.dumps({"type": "start", "version": version, **start_options()}))
        with self.assertRaises(ValueError):
            parse_message(json.dumps({"type": "start", **start_options()}))
        with self.assertRaises(ValidationError):
            Heartbeat(run_id="this is not a run id")

    def test_oversized_and_ambiguous_messages_are_rejected(self):
        with patch("demo.interactive.protocol.messages.MAX_WIRE_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "wire size limit"):
                parse_message("[" + " " * 10 + "]")
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            parse_message(f'{{"type":"heartbeat","run_id":"{RUN_ID}","run_id":"{RUN_ID}"}}')
        with self.assertRaisesRegex(ValueError, "invalid JSON number"):
            parse_message(f'{{"type":"ack","run_id":"{RUN_ID}","seq":1,"ok":true,"result":NaN}}')

    def test_operations_validate_exact_arguments(self):
        command = Command(
            run_id=RUN_ID,
            seq=1,
            op="start_whole_body_motion",
            args=json_value({"arm_path": np.zeros((1, 8)), "base_configs": np.zeros((1, 3))}),
        )
        self.assertEqual(command.args, {"arm_path": [ARM], "base_configs": [BASE]})
        for operation, arguments in (
            ("__getattr__", {}),
            ("get_base_pose", {"frame": "somewhere"}),
            ("start_whole_body_motion", {"arm_path": [ARM], "base_configs": []}),
            ("send_joint_values", {"target_joints": ARM[:-1], "duration": 1}),
            ("move_base", {"linear_x": "1", "angular_z": 0}),
            ("move_base", {"linear_x": 1, "angular_z": np.inf}),
            ("navigate_to", {"position": BASE, "orientation": [0, 0, 0, 0]}),
        ):
            with self.subTest(operation=operation), self.assertRaises(ValidationError):
                Command(run_id=RUN_ID, seq=1, op=operation, args=arguments)

    def test_acknowledgements_separate_failure_from_result(self):
        with self.assertRaises(ValidationError):
            Ack(run_id=RUN_ID, seq=1, ok=False)
        with self.assertRaises(ValidationError):
            Ack(run_id=RUN_ID, seq=1, ok=False, result=True, error="Timeout")
        with self.assertRaises(ValidationError):
            decode_result("is_motion_done", None)
        self.assertIs(decode_result("is_motion_done", False), False)
        self.assertIsNone(encode_result("send_joint_values", object()))

    def test_remote_joint_command_preserves_the_planner_success_signal(self):
        from demo.interactive.remote.robot_env import RemoteRobotEnv

        connection = Mock()
        connection.recv_bytes.return_value = Ack(run_id=RUN_ID, seq=1, ok=True).model_dump_json().encode()
        env = RemoteRobotEnv(connection, Start(**start_options()))
        self.assertIs(env.send_joint_values(ARM, duration=5), True)
        sent = parse_message(connection.send_bytes.call_args.args[0])
        self.assertEqual(sent.op, "send_joint_values")
        self.assertEqual(sent.args, {"target_joints": ARM, "duration": 5})

    def test_snapshot_roundtrip_is_aligned_and_keeps_simulator_joint_shape(self):
        original = dict(
            rgb=np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            depth=np.arange(6, dtype=np.float32).reshape(2, 3) / 10,
            segmentation=np.arange(6, dtype=np.int32).reshape(2, 3, 1),
            intrinsics=np.eye(3),
            joint_states=(["arm", "yaw"], [np.float32(0.1), 0.0]),
        )
        body = encode_result("get_sensor_snapshot", original)
        ack = Ack(run_id=RUN_ID, seq=1, ok=True, result=body)
        result = decode_result("get_sensor_snapshot", parse_message(ack.model_dump_json()).result)
        for name in ("rgb", "depth", "segmentation", "intrinsics"):
            np.testing.assert_array_equal(original[name], result[name])
        self.assertEqual(result["joint_states"], original["joint_states"])
        with self.assertRaisesRegex(ValueError, "RGB must match depth"):
            encode_result("get_sensor_snapshot", original | {"rgb": np.zeros((4, 4, 3), dtype="uint8")})

    def test_remote_camera_intrinsics_reuse_the_latest_observed_calibration(self):
        from demo.interactive.remote.robot_env import RemoteRobotEnv

        snapshot = dict(
            rgb=np.zeros((2, 2, 3), dtype=np.uint8),
            depth=np.ones((2, 2), dtype=np.float32),
            joint_states=(["yaw"], [0.0]),
        )
        first = np.diag([500.0, 500.0, 1.0])
        updated = np.diag([600.0, 600.0, 1.0])
        connection = Mock()
        connection.recv_bytes.side_effect = [
            Ack(
                run_id=RUN_ID, seq=seq, ok=True,
                result=encode_result("get_sensor_snapshot", snapshot | {"intrinsics": calibration}),
            ).model_dump_json().encode()
            for seq, calibration in enumerate((first, updated), start=1)
        ]
        env = RemoteRobotEnv(connection, Start(**start_options()))
        observed = env.get_camera_intrinsics()
        np.testing.assert_array_equal(observed, first)
        observed[0, 0] = 0
        np.testing.assert_array_equal(env.get_camera_intrinsics(), first)
        self.assertEqual(connection.send_bytes.call_count, 1)
        env.get_sensor_snapshot()
        np.testing.assert_array_equal(env.get_camera_intrinsics(), updated)
        self.assertEqual(connection.send_bytes.call_count, 2)


class RestSchemaTests(unittest.TestCase):
    def test_whole_body_and_ik_use_finite_and_aligned_numeric_data(self):
        points = encode_array(np.zeros((34, 3), dtype=np.float32))
        request = WholeBodyRequest(
            start_base=BASE, goal_base=BASE, start_arm=ARM, goal_arm=ARM, obstacles=[{"points": points, "radius_m": 0.03}]
        )
        self.assertEqual(request.planner, "rrtc")
        with self.assertRaises(ValidationError):
            WholeBodyResponse(status="planned", arm_path=[ARM], base_path=[])
        self.assertEqual(WholeBodyResponse(status="no_path").arm_path, [])
        self.assertIsNone(IKResponse(status="no_solution").arm)
        with self.assertRaises(ValidationError):
            IKRequest(goal_xyz=BASE, goal_xyzw=[0, 0, 0, 2], base=BASE, seed_arm=ARM)

    def test_detector_input_mode_and_calibration_are_required(self):
        request_data = dict(detector="graspnet", input_mode="point_cloud", full_pc=[BASE], segment_pc=[BASE])
        self.assertEqual(GraspDetectionRequest(**request_data).segment_pc, [tuple(BASE)])
        with self.assertRaises(ValidationError):
            GraspDetectionRequest(**(request_data | {"input_mode": "rgbd"}))
        with self.assertRaises(ValidationError):
            GraspDetectionRequest(**(request_data | {"detector": "contactdiffusion"}))
        pose = np.eye(4).tolist()
        with self.assertRaises(ValidationError):
            GraspDetectionResponse(pred_grasps_cam=[pose], scores=[])
        self.assertEqual(GraspDetectionResponse(pred_grasps_cam=[], scores=[]).scores, [])


if __name__ == "__main__":
    unittest.main()
