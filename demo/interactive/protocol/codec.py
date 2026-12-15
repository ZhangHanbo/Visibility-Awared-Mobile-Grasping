"""Encode numeric observations and results across the simulator boundary."""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
from math import prod

import numpy as np

from .messages import (
    MAX_ARRAY_BYTES,
    MAX_ARRAY_DIMENSION,
    MAX_ARRAY_HEADER_BYTES,
    VOID_OPERATIONS,
    ArrayPacket,
    EnvOp,
    GripperStatus,
    JointStates,
    SensorSnapshot,
    validate_result,
)


def encode_array(array: np.ndarray) -> ArrayPacket:
    """Encode a bounded, finite numeric array as a little-endian .npy packet."""
    array = np.asarray(array)
    if array.dtype.kind not in "biuf" or array.dtype.itemsize > 8:
        raise ValueError("expected a numeric array with a supported dtype")
    if not 1 <= array.ndim <= 4 or any(size > MAX_ARRAY_DIMENSION for size in array.shape):
        raise ValueError("array dimensions are outside the supported range")
    if array.nbytes > MAX_ARRAY_BYTES:
        raise ValueError("array exceeds the size limit")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("array contains nonfinite values")
    array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return ArrayPacket(
        dtype=array.dtype.str,
        shape=array.shape,
        data=base64.b64encode(buffer.getbuffer()).decode("ascii"),
    )


def _read_header(buffer: BytesIO):
    version = np.lib.format.read_magic(buffer)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(buffer, max_header_size=MAX_ARRAY_HEADER_BYTES)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(buffer, max_header_size=MAX_ARRAY_HEADER_BYTES)
    raise ValueError("unsupported .npy version")


def decode_array(
    packet: ArrayPacket | dict,
    *,
    dtype=None,
    shape: tuple[int | None, ...] | None = None,
) -> np.ndarray:
    """Validate .npy metadata before loading. A None shape element accepts any size."""
    packet = ArrayPacket.model_validate(packet)
    expected_dtype = np.dtype(packet.dtype)
    if dtype is not None and expected_dtype != np.dtype(dtype).newbyteorder("<"):
        raise ValueError("array does not have the expected dtype")
    if shape is not None and (
        len(packet.shape) != len(shape)
        or any(expected is not None and actual != expected for actual, expected in zip(packet.shape, shape))
    ):
        raise ValueError("array does not have the expected shape")
    try:
        blob = base64.b64decode(packet.data, validate=True)
        buffer = BytesIO(blob)
        actual_shape, _, actual_dtype = _read_header(buffer)
    except (binascii.Error, ValueError, EOFError, OSError, OverflowError) as error:
        raise ValueError("invalid base64 .npy array") from error
    if actual_shape != packet.shape or actual_dtype != expected_dtype:
        raise ValueError(".npy header does not match the declared dtype and shape")
    if len(blob) != buffer.tell() + prod(packet.shape) * expected_dtype.itemsize:
        raise ValueError(".npy length does not match the declared shape")
    # The validated shape, dtype, and data length bound NumPy's allocation.
    buffer.seek(0)
    array = np.load(buffer, allow_pickle=False, max_header_size=MAX_ARRAY_HEADER_BYTES)
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("array contains nonfinite values")
    return np.ascontiguousarray(array)


def json_value(value):
    """Convert native vectors and scalars to values accepted by JSON models."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    return value


def _joint_states(value) -> JointStates:
    if isinstance(value, (JointStates, dict)):
        return JointStates.model_validate(json_value(value))
    names, positions = value
    return JointStates(names=json_value(names), positions=json_value(positions))


def encode_result(op: EnvOp | str, result):
    """Encode a native RobotEnv result for an acknowledgement."""
    op = EnvOp(op)
    if op in VOID_OPERATIONS:
        # Some simulator setters return the full last Gym step. Their public
        # protocol acknowledgement only needs to indicate successful execution.
        return None
    if op == EnvOp.GET_JOINT_STATES and result is not None:
        result = _joint_states(result).model_dump(mode="json")
    elif op == EnvOp.GET_SENSOR_SNAPSHOT and result is not None:
        segmentation = result.get("segmentation")
        snapshot = SensorSnapshot(
            rgb=encode_array(result["rgb"]),
            depth=encode_array(result["depth"]),
            segmentation=encode_array(segmentation) if segmentation is not None else None,
            intrinsics=json_value(result["intrinsics"]),
            joint_states=_joint_states(result["joint_states"]),
        )
        result = snapshot.model_dump(mode="json")
    elif op == EnvOp.GET_GRIPPER_STATUS:
        result = GripperStatus.model_validate(json_value(result)).model_dump(mode="json")
    else:
        result = json_value(result)
    validate_result(op, result)
    return result


def decode_result(op: EnvOp | str, result):
    """Validate and reconstruct a native RobotEnv result from an acknowledgement."""
    result = validate_result(op, result)
    if isinstance(result, SensorSnapshot):
        snapshot = {
            "rgb": decode_array(result.rgb),
            "depth": decode_array(result.depth),
            "intrinsics": np.asarray(result.intrinsics, dtype=np.float64),
            "joint_states": (result.joint_states.names, result.joint_states.positions),
        }
        if result.segmentation is not None:
            snapshot["segmentation"] = decode_array(result.segmentation)
        return snapshot
    if isinstance(result, JointStates):
        return result.names, result.positions
    if isinstance(result, GripperStatus):
        return result.model_dump()
    if EnvOp(op) == EnvOp.GET_CAMERA_POSE and result is not None:
        return np.asarray(result, dtype=np.float64)
    return result
