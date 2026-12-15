"""Numerical Fetch motion planning and IK, independent of a simulation scene."""

import numpy as np

from demo.interactive.protocol.codec import decode_array
from demo.interactive.protocol.messages import (
    IKRequest,
    IKResponse,
    WholeBodyRequest,
    WholeBodyResponse,
)


def _modules():
    import vamp

    robot, _, planning, simplification = vamp.configure_robot_and_planner_with_kwargs(
        "fetch", "rrtc", sampler_name="halton"
    )
    return vamp, robot, planning, simplification


def _environment(vamp, obstacles, bounds=None):
    env = vamp.Environment()
    minimum, maximum = vamp.ROBOT_RADII_RANGES["fetch"]
    for obstacle in obstacles:
        points = decode_array(obstacle.points)
        if points.size:
            if bounds is not None:
                bounds[0] = np.minimum(bounds[0], points[:, :2].min(axis=0))
                bounds[1] = np.maximum(bounds[1], points[:, :2].max(axis=0))
            if len(points) == 1:
                # VAMP's SIMD point-cloud index requires at least one split.
                env.add_sphere(vamp.Sphere(points[0].tolist(), obstacle.radius_m))
            else:
                env.add_pointcloud(points.tolist(), minimum, maximum, obstacle.radius_m)
    return env


def check_native():
    """Probe actual extension and TRAC-IK initialization within the native worker."""
    results = {}
    try:
        _, robot, _, _ = _modules()
        if robot.dimension() != 8:
            raise RuntimeError("VAMP Fetch robot does not provide an eight-joint arm")
        results["planner"] = {"ready": True}
    except Exception as error:
        results["planner"] = {"ready": False, "reason": str(error)}

    try:
        from grasp_anywhere.robot.ik.trac_api import trac_limits_fixed_base

        lower, upper = trac_limits_fixed_base()
        if len(lower) != 8 or len(upper) != 8:
            raise RuntimeError("TRAC-IK Fetch solver does not provide an eight-joint arm")
        if not results["planner"]["ready"]:
            raise RuntimeError(results["planner"]["reason"])
        results["ik"] = {"ready": True}
    except Exception as error:
        results["ik"] = {"ready": False, "reason": str(error)}
    return results


def whole_body(raw_request):
    from grasp_anywhere.robot.utils.whole_body_planners import (
        plan_fcit_wb_whole_body,
        plan_rrtc_whole_body,
    )

    request = WholeBodyRequest.model_validate(raw_request)
    vamp, robot, planning, simplification = _modules()
    start_arm, goal_arm, start_base, goal_base = (
        [round(value, 3) for value in config]
        for config in (request.start_arm, request.goal_arm, request.start_base, request.goal_base)
    )
    bounds = np.sort(np.asarray([start_base[:2], goal_base[:2]]), axis=0)
    env = _environment(vamp, request.obstacles, bounds)
    if not (
        robot.validate_whole_body_config(start_arm, start_base, env)
        and robot.validate_whole_body_config(goal_arm, goal_base, env)
    ):
        return WholeBodyResponse(status="no_path", base_path=[], arm_path=[]).model_dump()
    sampler = robot.halton()
    sampler.skip(0)
    args = start_arm, goal_arm, start_base, goal_base, env, robot
    if request.planner == "fcit_wb":
        xmin, ymin = bounds[0] - 0.1
        xmax, ymax = bounds[1] + 0.1
        result = plan_fcit_wb_whole_body(
            *args, (xmin, xmax, ymin, ymax), random_generator=sampler, interpolate_density=0.08
        )
    else:
        result = plan_rrtc_whole_body(
            *args, planning, simplification, sampler, interpolate_density=0.03
        )
    return WholeBodyResponse(
        status="planned" if result["success"] else "no_path",
        base_path=result["base_configs"] or [],
        arm_path=result["arm_path"] or [],
        stats=result["stats"],
    ).model_dump()


def inverse_kinematics(raw_request):
    from grasp_anywhere.robot.ik.trac_api import trac_solve_fixed_base_arm

    request = IKRequest.model_validate(raw_request)
    vamp, robot, _, _ = _modules()
    env = _environment(vamp, request.obstacles)
    quaternion = np.asarray(request.goal_xyzw)
    quaternion = (quaternion / np.linalg.norm(quaternion)).tolist()
    arm = trac_solve_fixed_base_arm(
        list(request.seed_arm), list(request.base), list(request.goal_xyz), quaternion
    )
    if arm is None or not robot.validate_whole_body_config(arm, list(request.base), env):
        return IKResponse(status="no_solution", arm=None).model_dump()
    return IKResponse(status="solved", arm=list(arm)).model_dump()
