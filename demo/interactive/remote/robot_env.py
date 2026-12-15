"""Robot API backed by the local simulator's execution and sensor snapshots."""

from math import atan2, cos, sin

from demo.interactive.protocol.codec import decode_result, json_value
from demo.interactive.protocol.messages import Ack, Command, parse_message
from grasp_anywhere.envs.base import RobotEnv


class RemoteRobotEnv(RobotEnv):
    def __init__(self, connection, start):
        self.connection = connection
        self.start = start
        self.sequence = 0
        self.failure = None
        self._camera_intrinsics = None

    def _call(self, op, **args):
        if self.failure is not None:
            raise self.failure
        self.sequence += 1
        try:
            command = Command(
                type="command",
                run_id=self.start.run_id,
                seq=self.sequence,
                op=op,
                args={key: json_value(value) for key, value in args.items()},
            )
            self.connection.send_bytes(command.model_dump_json().encode())
            ack = parse_message(self.connection.recv_bytes())
            if (
                not isinstance(ack, Ack)
                or ack.run_id != self.start.run_id
                or ack.seq != self.sequence
            ):
                raise RuntimeError(f"Invalid local acknowledgement for {op}")
            if not ack.ok:
                raise RuntimeError(f"Local {op} failed: {ack.error}")
            return decode_result(command.op, ack.result)
        except Exception as error:
            self.failure = error
            raise

    def get_sensor_snapshot(self):
        snapshot = self._call("get_sensor_snapshot")
        if snapshot is not None:
            self._camera_intrinsics = snapshot["intrinsics"].copy()
        return snapshot

    def get_joint_states(self):
        return self._call("get_joint_states")

    def get_rgb(self):
        snapshot = self.get_sensor_snapshot()
        return snapshot["rgb"] if snapshot is not None else None

    def get_depth(self):
        snapshot = self.get_sensor_snapshot()
        return snapshot["depth"] if snapshot is not None else None

    def get_camera_intrinsics(self):
        if self._camera_intrinsics is None:
            self.get_sensor_snapshot()
        if self._camera_intrinsics is not None:
            return self._camera_intrinsics.copy()
        return None

    def get_base_pose(self, world_frame="map", robot_base_frame="base_link"):
        return self._call("get_base_pose")

    def get_base_pose_from_joints(self, joints):
        x, y, yaw = (
            joints[name] + offset
            for name, offset in zip(
                self.start.base_joint_names, self.start.base_qpos_offset
            )
        )
        return x, y, atan2(sin(yaw), cos(yaw))

    def get_target_segmentation_id(self, target_actor):
        if target_actor == self.start.target_actor:
            return self.start.target_segmentation_id
        return None

    def get_camera_pose(self, camera_frame="head_camera_rgb_optical_frame"):
        return self._call("get_camera_pose")

    def execute_whole_body_motion(self, arm_path, base_configs):
        return self._call(
            "execute_whole_body_motion", arm_path=arm_path, base_configs=base_configs
        )

    def start_whole_body_motion(self, arm_path, base_configs):
        return self._call(
            "start_whole_body_motion", arm_path=arm_path, base_configs=base_configs
        )

    def stop_whole_body_motion(self):
        return self._call("stop_whole_body_motion")

    def is_motion_done(self):
        return self._call("is_motion_done")

    def get_motion_result(self):
        return self._call("get_motion_result")

    def get_arm_action_state(self):
        return self._call("get_arm_action_state")

    def cancel_arm_goals(self):
        return self._call("cancel_arm_goals")

    def cancel_torso_goals(self):
        return self._call("cancel_torso_goals")

    def cancel_head_goals(self):
        return self._call("cancel_head_goals")

    def get_arm_action_result(self):
        return self._call("get_arm_action_result")

    def send_joint_values(self, target_joints, duration):
        self._call(
            "send_joint_values", target_joints=target_joints, duration=duration
        )
        # The simulator acknowledges the command without sending its Gym step
        # result. Existing planners use None to signal a failed command.
        return True

    def execute_joint_trajectory(self, trajectory_points, duration):
        return self._call(
            "execute_joint_trajectory", trajectory_points=trajectory_points, duration=duration
        )

    def start_joint_trajectory_async(self, trajectory_points, duration):
        return self._call(
            "start_joint_trajectory_async",
            trajectory_points=trajectory_points,
            duration=duration,
        )

    def move_base(self, linear_x, angular_z):
        return self._call("move_base", linear_x=linear_x, angular_z=angular_z)

    def stop_base(self):
        return self._call("stop_base")

    def navigate_to(self, position, orientation):
        return self._call("navigate_to", position=position, orientation=orientation)

    def set_torso_height(self, height, duration):
        return self._call("set_torso_height", height=height, duration=duration)

    def control_gripper(self, position, max_effort):
        return self._call("control_gripper", position=position, max_effort=max_effort)

    def get_gripper_status(self):
        return self._call("get_gripper_status")

    def move_head(self, pan, tilt, duration):
        return self._call("move_head", pan=pan, tilt=tilt, duration=duration)

    def get_monitoring_results(self):
        return self._call("get_monitoring_results")

    def spawn_manipulation_obstacles(self, target_position):
        if self.start.dynamic_obstacles:
            self._call("spawn_manipulation_obstacles", target_position=target_position)

    def record_navigation_replan(self, previous_base_path, new_base_path, current_base):
        if self.start.dynamic_obstacles:
            self._call(
                "record_navigation_replan",
                previous_base_path=previous_base_path,
                new_base_path=new_base_path,
                current_base=current_base,
            )
