"""Versioned messages for the Fetch simulator, planner, and detector."""

from __future__ import annotations

import json
from enum import StrEnum
from math import isclose, prod
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
)


PROTOCOL_VERSION = 1
MAX_WIRE_BYTES = 32 * 1024 * 1024
MAX_ARRAY_BYTES = 8 * 1024 * 1024
MAX_ARRAY_HEADER_BYTES = 1024
MAX_ARRAY_DIMENSION = 1_000_000
MAX_ARRAY_BASE64 = 4 * ((MAX_ARRAY_BYTES + MAX_ARRAY_HEADER_BYTES + 2) // 3)
MAX_WAYPOINTS = 10_000

ArrayDtype = Literal["|b1", "|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8", "<f2", "<f4", "<f8"]
Float = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveFloat = Annotated[Float, Field(gt=0)]
UnitFloat = Annotated[Float, Field(ge=0, le=1)]
Index = Annotated[StrictInt, Field(ge=0, le=2**53 - 1)]
Name = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
StatusText = Annotated[str, Field(strict=True, max_length=4096)]
Vec3 = tuple[Float, Float, Float]
Vec4 = tuple[Float, Float, Float, Float]
Mat3 = tuple[Vec3, Vec3, Vec3]
Mat4 = tuple[Vec4, Vec4, Vec4, Vec4]
Arm = tuple[Float, Float, Float, Float, Float, Float, Float, Float]
ArmPath = Annotated[list[Arm], Field(max_length=MAX_WAYPOINTS)]
BasePath = Annotated[list[Vec3], Field(max_length=MAX_WAYPOINTS)]
Method = Literal["default", "sequential", "nav_manip", "nav_prepose", "closed_loop", "no_velocity"]
Detector = Literal["graspnet", "contactdiffusion"]
MapSource = Literal["auto", "canonical", "live_depth"]


def _uuid(value: str) -> str:
    identifier = UUID(value)
    if value not in (identifier.hex, str(identifier)):
        raise ValueError("run_id must be a lowercase UUID")
    return value


def _unit_quaternion(value: Vec4) -> Vec4:
    if not isclose(sum(component * component for component in value), 1.0, abs_tol=1e-5):
        raise ValueError("expected a unit XYZW quaternion")
    return value


RunId = Annotated[str, Field(strict=True, min_length=32, max_length=36), AfterValidator(_uuid)]
Quaternion = Annotated[Vec4, AfterValidator(_unit_quaternion)]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ArrayPacket(WireModel):
    """A numeric NumPy array encoded as base64 .npy data."""

    model_config = ConfigDict(revalidate_instances="always")
    dtype: ArrayDtype
    shape: Annotated[
        tuple[Annotated[StrictInt, Field(ge=0, le=MAX_ARRAY_DIMENSION)], ...],
        Field(min_length=1, max_length=4),
    ]
    data: Annotated[str, Field(strict=True, min_length=1, max_length=MAX_ARRAY_BASE64)]

    @model_validator(mode="after")
    def check_size(self) -> ArrayPacket:
        if prod(self.shape) * int(self.dtype[-1]) > MAX_ARRAY_BYTES:
            raise ValueError("array exceeds the size limit")
        return self


class JointStates(WireModel):
    names: Annotated[list[Name], Field(min_length=1, max_length=64)]
    positions: Annotated[list[Float], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def check_names(self) -> JointStates:
        if len(self.names) != len(self.positions) or len(set(self.names)) != len(self.names):
            raise ValueError("joint names must be unique and align with the positions")
        return self


class SensorSnapshot(WireModel):
    rgb: ArrayPacket
    depth: ArrayPacket
    segmentation: ArrayPacket | None = None
    intrinsics: Mat3
    joint_states: JointStates

    @model_validator(mode="after")
    def check_camera_arrays(self) -> SensorSnapshot:
        if len(self.depth.shape) != 2 or any(size < 1 for size in self.depth.shape):
            raise ValueError("depth must have nonempty shape (H, W) in metres")
        if self.depth.dtype not in ("<f4", "<f8"):
            raise ValueError("depth must use float32 or float64 metres")
        if self.rgb.shape != (*self.depth.shape, 3) or self.rgb.dtype != "|u1":
            raise ValueError("RGB must match depth with shape (H, W, 3) and uint8 dtype")
        if self.segmentation is not None and (
            self.segmentation.shape not in (self.depth.shape, (*self.depth.shape, 1))
            or self.segmentation.dtype[-2] not in ("i", "u")
        ):
            raise ValueError("segmentation must use integer IDs aligned with depth")
        return self


class GripperStatus(WireModel):
    position: UnitFloat
    stalled: StrictBool
    reached_goal: StrictBool


class Start(WireModel):
    type: Literal["start"] = "start"
    version: Literal[1] = PROTOCOL_VERSION
    run_id: RunId
    scene_id: Name
    task_id: Index
    target_actor: Name
    target_xyz: Vec3
    method: Method
    detector: Detector
    max_attempts: Annotated[StrictInt, Field(ge=1, le=10)]
    replanning: StrictBool
    dynamic_obstacles: StrictBool
    base_joint_names: tuple[Name, Name, Name]
    base_qpos_offset: Vec3
    target_segmentation_id: Index | None = None
    map_source: MapSource = "auto"

    @field_validator("version", mode="before")
    @classmethod
    def check_version_integer(cls, value):
        if type(value) is not int:
            raise ValueError("protocol version must be an integer")
        return value

    @model_validator(mode="after")
    def check_base_names(self) -> Start:
        if len(set(self.base_joint_names)) != len(self.base_joint_names):
            raise ValueError("base joint names must be unique")
        return self


class EnvOp(StrEnum):
    GET_SENSOR_SNAPSHOT = "get_sensor_snapshot"
    GET_JOINT_STATES = "get_joint_states"
    GET_BASE_POSE = "get_base_pose"
    GET_CAMERA_POSE = "get_camera_pose"
    EXECUTE_WHOLE_BODY_MOTION = "execute_whole_body_motion"
    START_WHOLE_BODY_MOTION = "start_whole_body_motion"
    STOP_WHOLE_BODY_MOTION = "stop_whole_body_motion"
    IS_MOTION_DONE = "is_motion_done"
    GET_MOTION_RESULT = "get_motion_result"
    GET_ARM_ACTION_STATE = "get_arm_action_state"
    CANCEL_ARM_GOALS = "cancel_arm_goals"
    CANCEL_TORSO_GOALS = "cancel_torso_goals"
    CANCEL_HEAD_GOALS = "cancel_head_goals"
    GET_ARM_ACTION_RESULT = "get_arm_action_result"
    SEND_JOINT_VALUES = "send_joint_values"
    EXECUTE_JOINT_TRAJECTORY = "execute_joint_trajectory"
    START_JOINT_TRAJECTORY_ASYNC = "start_joint_trajectory_async"
    MOVE_BASE = "move_base"
    STOP_BASE = "stop_base"
    NAVIGATE_TO = "navigate_to"
    SET_TORSO_HEIGHT = "set_torso_height"
    CONTROL_GRIPPER = "control_gripper"
    GET_GRIPPER_STATUS = "get_gripper_status"
    MOVE_HEAD = "move_head"
    GET_MONITORING_RESULTS = "get_monitoring_results"
    SPAWN_MANIPULATION_OBSTACLES = "spawn_manipulation_obstacles"
    RECORD_NAVIGATION_REPLAN = "record_navigation_replan"


class _WholeBodyArgs(WireModel):
    arm_path: ArmPath
    base_configs: BasePath

    @model_validator(mode="after")
    def check_path_alignment(self) -> _WholeBodyArgs:
        if len(self.arm_path) != len(self.base_configs):
            raise ValueError("arm and base paths must have the same length")
        return self


class _JointArgs(WireModel):
    target_joints: Arm
    duration: PositiveFloat


class _TrajectoryArgs(WireModel):
    trajectory_points: ArmPath
    duration: PositiveFloat


class _MoveBaseArgs(WireModel):
    linear_x: Float
    angular_z: Float


class _NavigateArgs(WireModel):
    position: Vec3
    orientation: Quaternion


class _TorsoArgs(WireModel):
    height: Float
    duration: PositiveFloat


class _GripperArgs(WireModel):
    position: UnitFloat
    max_effort: Annotated[Float, Field(ge=0)]


class _HeadArgs(WireModel):
    pan: Float
    tilt: Float
    duration: PositiveFloat


class _SpawnArgs(WireModel):
    target_position: Vec3


class _ReplanArgs(WireModel):
    previous_base_path: BasePath
    new_base_path: BasePath
    current_base: Vec3


_COMMAND_ARGS = {
    EnvOp.EXECUTE_WHOLE_BODY_MOTION: _WholeBodyArgs,
    EnvOp.START_WHOLE_BODY_MOTION: _WholeBodyArgs,
    EnvOp.SEND_JOINT_VALUES: _JointArgs,
    EnvOp.EXECUTE_JOINT_TRAJECTORY: _TrajectoryArgs,
    EnvOp.START_JOINT_TRAJECTORY_ASYNC: _TrajectoryArgs,
    EnvOp.MOVE_BASE: _MoveBaseArgs,
    EnvOp.NAVIGATE_TO: _NavigateArgs,
    EnvOp.SET_TORSO_HEIGHT: _TorsoArgs,
    EnvOp.CONTROL_GRIPPER: _GripperArgs,
    EnvOp.MOVE_HEAD: _HeadArgs,
    EnvOp.SPAWN_MANIPULATION_OBSTACLES: _SpawnArgs,
    EnvOp.RECORD_NAVIGATION_REPLAN: _ReplanArgs,
}


class Command(WireModel):
    type: Literal["command"] = "command"
    run_id: RunId
    seq: Index
    op: EnvOp
    args: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_args(self) -> Command:
        self.args = _COMMAND_ARGS.get(self.op, WireModel).model_validate(self.args).model_dump(mode="json")
        return self


class Ack(WireModel):
    type: Literal["ack"] = "ack"
    run_id: RunId
    seq: Index
    ok: StrictBool
    result: JsonValue = None
    error: StatusText | None = None

    @model_validator(mode="after")
    def check_status(self) -> Ack:
        if (self.ok and self.error is not None) or (not self.ok and (not self.error or self.result is not None)):
            raise ValueError("failed acknowledgements require an error and no result")
        return self


class Heartbeat(WireModel):
    type: Literal["heartbeat"] = "heartbeat"
    run_id: RunId


class Cancel(WireModel):
    type: Literal["cancel"] = "cancel"
    run_id: RunId


class Finished(WireModel):
    type: Literal["finished"] = "finished"
    run_id: RunId
    planner_success: StrictBool
    planner_message: StatusText
    map_source: Literal["canonical", "live_depth"] | None = None


class Error(WireModel):
    type: Literal["error"] = "error"
    run_id: RunId
    message: StatusText


Message = Annotated[Start | Command | Ack | Heartbeat | Cancel | Finished | Error, Field(discriminator="type")]
_MESSAGE_ADAPTER = TypeAdapter(Message)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _reject_constant(token):
    raise ValueError(f"invalid JSON number {token}")


def parse_message(data: str | bytes) -> Message:
    """Parse one complete WebSocket message, with a cap before JSON decoding."""
    if len(data) > MAX_WIRE_BYTES or (isinstance(data, str) and len(data.encode("utf-8")) > MAX_WIRE_BYTES):
        raise ValueError("message exceeds the wire size limit")
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    try:
        body = json.loads(data, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except RecursionError as error:
        raise ValueError("JSON message is nested too deeply") from error
    if isinstance(body, dict) and body.get("type") == "start" and type(body.get("version")) is not int:
        raise ValueError("start messages require an integer protocol version")
    return _MESSAGE_ADAPTER.validate_python(body)


_OP_RESULTS = {
    EnvOp.GET_SENSOR_SNAPSHOT: SensorSnapshot | None,
    EnvOp.GET_JOINT_STATES: JointStates | None,
    EnvOp.GET_BASE_POSE: Vec3 | None,
    EnvOp.GET_CAMERA_POSE: Mat4 | None,
    EnvOp.EXECUTE_WHOLE_BODY_MOTION: StrictBool,
    EnvOp.START_WHOLE_BODY_MOTION: StrictBool,
    EnvOp.IS_MOTION_DONE: StrictBool,
    EnvOp.GET_MOTION_RESULT: StrictBool,
    EnvOp.GET_ARM_ACTION_STATE: Annotated[StrictInt, Field(ge=0, le=9)],
    EnvOp.GET_ARM_ACTION_RESULT: StrictBool,
    EnvOp.EXECUTE_JOINT_TRAJECTORY: StrictBool,
    EnvOp.START_JOINT_TRAJECTORY_ASYNC: StrictBool,
    EnvOp.GET_GRIPPER_STATUS: GripperStatus,
    EnvOp.GET_MONITORING_RESULTS: tuple[StrictBool, StrictBool],
}
_EMPTY_RESULT = TypeAdapter(type(None))
_RESULT_ADAPTERS = {operation: TypeAdapter(annotation) for operation, annotation in _OP_RESULTS.items()}
VOID_OPERATIONS = frozenset(EnvOp) - _RESULT_ADAPTERS.keys()


def validate_result(op: EnvOp | str, result: JsonValue):
    """Validate an acknowledgement result against the operation the caller sent."""
    return _RESULT_ADAPTERS.get(EnvOp(op), _EMPTY_RESULT).validate_python(result)


class ObstacleCloud(WireModel):
    points: ArrayPacket
    radius_m: PositiveFloat

    @model_validator(mode="after")
    def check_points(self) -> ObstacleCloud:
        if len(self.points.shape) != 2 or self.points.shape[1] != 3 or self.points.dtype not in ("<f4", "<f8"):
            raise ValueError("obstacle points must have shape (N, 3) and use float32 or float64 metres")
        return self


class WholeBodyRequest(WireModel):
    start_base: Vec3
    start_arm: Arm
    goal_base: Vec3
    goal_arm: Arm
    obstacles: Annotated[list[ObstacleCloud], Field(max_length=8)] = Field(default_factory=list)
    planner: Literal["rrtc", "fcit_wb"] = "rrtc"


class IKRequest(WireModel):
    goal_xyz: Vec3
    goal_xyzw: Quaternion
    base: Vec3
    seed_arm: Arm
    obstacles: Annotated[list[ObstacleCloud], Field(max_length=8)] = Field(default_factory=list)


class WholeBodyResponse(WireModel):
    status: Literal["planned", "no_path"]
    arm_path: ArmPath = Field(default_factory=list)
    base_path: BasePath = Field(default_factory=list)
    stats: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_path_alignment(self) -> WholeBodyResponse:
        if len(self.arm_path) != len(self.base_path) or (self.status == "planned") != bool(self.arm_path):
            raise ValueError("whole-body success requires aligned, nonempty paths")
        return self


class IKResponse(WireModel):
    status: Literal["solved", "no_solution"]
    arm: Arm | None = None

    @model_validator(mode="after")
    def check_solution(self) -> IKResponse:
        if (self.status == "solved") != (self.arm is not None):
            raise ValueError("solved IK requires one arm configuration")
        return self


_Image = Annotated[str, Field(strict=True, min_length=1, max_length=MAX_ARRAY_BASE64)]
_PointCloud = Annotated[list[Vec3], Field(max_length=MAX_ARRAY_DIMENSION)]
_FlatIntrinsics = Annotated[list[Float], Field(min_length=9, max_length=9)]


class GraspDetectionRequest(WireModel):
    detector: Detector
    input_mode: Literal["rgbd", "point_cloud"]
    image_rgb: _Image | None = None
    image_depth: _Image | None = None
    segmap: _Image | None = None
    K: Mat3 | _FlatIntrinsics | None = None
    segmap_id: Index | None = None
    full_pc: _PointCloud | None = None
    segment_pc: _PointCloud | None = None
    base_from_camera: Mat4 | None = None

    @model_validator(mode="after")
    def check_mode_fields(self) -> GraspDetectionRequest:
        depth_fields = (self.image_rgb, self.image_depth, self.segmap, self.K, self.segmap_id)
        cloud_fields = (self.full_pc, self.segment_pc)
        if self.input_mode == "rgbd":
            if any(value is None for value in depth_fields) or any(value is not None for value in cloud_fields):
                raise ValueError("depth segmentation requires RGB, depth, segmap, K, and segmap_id")
        elif any(value is None for value in cloud_fields) or any(value is not None for value in depth_fields):
            raise ValueError("point-cloud segmentation requires full_pc and segment_pc")
        if self.detector == "contactdiffusion" and self.base_from_camera is None:
            raise ValueError("ContactDiffusion requires base_from_camera")
        return self


class GraspDetectionResponse(WireModel):
    pred_grasps_cam: Annotated[list[Mat4], Field(max_length=MAX_WAYPOINTS)]
    scores: Annotated[list[Float], Field(max_length=MAX_WAYPOINTS)]
    contact_pts: Annotated[list[Vec3 | tuple[Vec3, Vec3]], Field(max_length=MAX_WAYPOINTS)] | None = None

    @model_validator(mode="after")
    def check_alignment(self) -> GraspDetectionResponse:
        count = len(self.pred_grasps_cam)
        if len(self.scores) != count or (self.contact_pts is not None and len(self.contact_pts) != count):
            raise ValueError("grasp poses, scores, and contacts must be aligned")
        return self
