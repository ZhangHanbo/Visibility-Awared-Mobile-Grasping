# Fetch interactive demo

The Mac runs ManiSkill physics, camera rendering, object placement, motion
execution, and video recording. The Ubuntu or WSL host runs VAMP whole-body
planning, TRAC-IK, the visibility-aware scheduler, and the configured grasp
detectors. The Mac launcher opens an SSH tunnel from the local simulator to the
planner. Both the browser app and the planner listen on loopback.

## Set up the Linux planner host

Run these commands from this repository on the Ubuntu or WSL host. The Conda
environment uses Python 3.11 and provides the Clang toolchain, RoboStack Noetic
bindings, and CPU PyTorch. The detector has its own environment and can use the
host GPU independently.

```bash
conda env create -f demo/interactive/environment.linux.yml
conda activate mobile_grasp

export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig"
export CMAKE_BUILD_PARALLEL_LEVEL=12
"${CXX:?Activate Conda to select the Clang compiler}" --version

python -m pip install scikit-build-core nanobind pybind11
python -m pip install --no-build-isolation --no-deps ./third_party/vamp ./third_party/pytracik
python setup.py build_ext --inplace
python -c 'import ikfast_fetch, pytracik, vamp; print(vamp.fetch.dimension())'
python -m pip check
```

The second install builds the vendored TRAC-IK and VAMP libraries.
`build_ext` builds `ikfast_fetch` in the checkout. Adjust
`CMAKE_BUILD_PARALLEL_LEVEL` for the host's available memory. Run the demo
commands from the checkout where the demo code and assets live.

### Planning maps and detector

Supply the benchmark maps on the planner host. The repository's public
resource archive is currently unavailable. The scheduler needs
`capability_map.pkl`, `reachability_map.pkl`, and
`torso_map.pkl` under `resources/` by default. It can also load `costmap.npz`
from the same directory. Set `service --maps-dir /path/to/maps` to use a
different directory. Standalone motion planning and IK use caller-supplied
obstacle points and can run without these files.

Generate a compatible set for interactive trials in the active Linux
`mobile_grasp` environment, after building IKFast. Choose an output directory
for your generated maps.

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.build_fetch_planning_maps \
  --out-dir ./generated-maps --n-samples 3000000 --seed 0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m demo.interactive service --maps-dir ./generated-maps
```

The generator samples Fetch joints within their limits and checks its batched
kinematics against IKFast before computing the maps. Three million samples
provide an estimate for the demo. The original benchmark maps use larger
samples and different binning. [Paper supplement](https://arxiv.org/html/2605.02487v2#A0.SS3)
The library path ensures Open3D and VAMP load the Conda C++ runtime on older
Linux hosts.

The optional per-scene point clouds use names such as `scene_7.ply`. The
planner searches for them in `benchmark/canonical_maps/` or
`canonical_maps/` under the maps directory, and at the path in
[`resources/grasp_benchmark.json`](../../resources/grasp_benchmark.json).
**Automatic** uses a canonical cloud when available and live depth otherwise.
**Canonical map** requires the scene cloud. **Live depth** builds the scene
from the robot's observations. All three scheduler modes still use the
capability, reachability, and torso maps.

Start a compatible Contact-GraspNet service with `GET /healthz` and
`POST /sample_grasp`. The default service address on the planner host is
`http://127.0.0.1:4003`. Start the planner in a separate terminal.

```bash
conda activate mobile_grasp
python -m demo.interactive service --detector-url http://127.0.0.1:4003
```

To offer ContactDiffusion too, start its Fetch service with the two-contact
checkpoint and matching observation preprocessor, then add
`--contactdiffusion-url http://127.0.0.1:4004` to the planner command. Select the
backend in the browser. See the [ContactDiffusion setup](../../README.md#use-contactdiffusion-for-fetch)
and [perception services](../../README.md#external-services) for detector
installation. The planner also accepts `--config`, `--maps-dir`, and `--port`.

```bash
curl -fsS http://127.0.0.1:8769/healthz
```

Check the individual `planner`, `ik`, `scheduler`, and `detector`
capabilities. `detector.backends` reports whether each backend is ready. The
overall status can be `degraded` while the standalone native endpoints remain
available.

## Set up the Mac simulator

From a copy of this checkout on the Mac, create the local environment and
download the ReplicaCAD scenes and YCB objects into the ManiSkill asset cache.

```bash
conda env create -f demo/interactive/environment.macos.yml
conda activate mobile_grasp

export MS_ASSET_DIR="$HOME/.maniskill"
python -m mani_skill.utils.download_asset -y ReplicaCAD
python -m mani_skill.utils.download_asset -y ycb
```

Keep the same `MS_ASSET_DIR` when launching the demo if you use a custom
location. ManiSkill adds the `data/` component to the asset root. See
[ManiSkill asset downloads](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html).

The environment includes a Vulkan loader and MoltenVK. The launcher checks
`VULKAN_SDK` and the active Conda environment for a MoltenVK manifest. To check
that the Conda driver exposes a physical device, run this in the active
environment.

```bash
VK_ICD_FILENAMES="$CONDA_PREFIX/share/vulkan/icd.d/MoltenVK_icd.json" vulkaninfo --summary
```

If the Conda driver cannot see a device, install the macOS Vulkan SDK with its
MoltenVK component and source its setup script before running the app. The
launcher respects an explicit `VK_DRIVER_FILES` or `VK_ICD_FILENAMES` pointing
to the SDK's `MoltenVK_icd.json` if you need to select that driver.
[macOS Vulkan SDK setup](https://vulkan.lunarg.com/doc/view/latest/mac/getting_started.html)

### Connect and launch

Verify the planner host's SSH key and set up key-based login using the host
name or alias in your SSH config. The launcher uses batch mode and strict host
key checking. Set `ssh_host` to your alias in a local copy of
[`config.example.yaml`](config.example.yaml).

```bash
cp demo/interactive/config.example.yaml demo/interactive/config.local.yaml
# Edit ssh_host in demo/interactive/config.local.yaml, then launch.
python -m demo.interactive local --config demo/interactive/config.local.yaml
```

Open [Fetch Interactive](http://127.0.0.1:8875). The default ports are `8769`
on the planner host, `18769` for the Mac's loopback SSH forward, and `8875`
for the browser. The YAML also sets the connection, request, and heartbeat
timeouts in seconds. Use the same `remote_port` on both hosts if you change it.
A service-side `--port` flag overrides the service YAML.

The local process starts and closes its own SSH forward. If you already own
the forward, use `--no-ssh`. This is the equivalent manual setup with the
default ports, using `lab-5090` as the SSH alias.

```bash
# Terminal 1 on the Mac
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18769:127.0.0.1:8769 lab-5090

# Terminal 2 on the Mac, in the active mobile_grasp environment
python -m demo.interactive local --no-ssh
```

The browser can load scenes and place targets while the planner is offline.
Planner and detector readiness appear in the browser.

### Run a task and replay it

1. Select a scene and target, then load the preview. Click a clear floor or
   furniture surface to move the target. The page displays its world XYZ in
   metres.
2. Choose **Mobile grasp**, **Whole-body plan**, or **Goal IK**. For grasping,
   pick the scheduler and detector, then run the task. For motion planning
   and IK, enter a goal and review the result before selecting **Execute in
   simulation**.
3. The interactive scheduler commands an 8 cm upward lift after closing the
   gripper. The simulator measures actual object height after the hold and
   requires at least 3 cm of lift, a stable hold, and no collisions to report
   success.
   Completed motion executions and grasp runs can be replayed or downloaded
   from the page. The Mac writes `result.json`, `replay.mp4` when encoding
   succeeds, and `ffmpeg.log` under
   `results/grasp_demo/interactive/<run-id>/`.

With the planning maps installed, select `scene_7` and target `0` to run
the strawberry task. Start with **Visibility-aware** and **Contact-GraspNet**,
then repeat with **Replanning** and **Dynamic obstacles** enabled under
**Grasp settings**. Compare the collision, hold, and dynamic-path fields in
the run results and play each replay to check what the robot did.

## Planner API

Run the examples on the Mac after establishing the SSH tunnel. On the planner
host use `http://127.0.0.1:8769` instead. The service exposes its generated
OpenAPI docs at `/docs`.

```bash
export PLANNER_URL=http://127.0.0.1:18769
curl -fsS "${PLANNER_URL}/healthz"
```

| Method and path | Request and response |
| --- | --- |
| `GET /healthz` | Overall `status` and per-capability `ready` flags, with reasons when unavailable |
| `POST /v1/motion/whole-body` | World `[x,y,yaw]` and eight arm joints at the start and goal. Returns `planned` with aligned `base_path` and `arm_path`, or `no_path`. |
| `POST /v1/ik` | Fixed world base, eight-joint seed, and world gripper position with a unit XYZW quaternion. Returns `solved` and `arm`, or `no_solution`. |
| `POST /v1/grasp-detection` | RGB-D plus a mask or camera-frame point clouds. Returns aligned `pred_grasps_cam`, `scores`, and `contact_pts` when provided by the detector. |
| `WS /v1/mobile-grasp` | A scheduler session with sequenced simulator commands, acknowledgements, heartbeats, and a final planner outcome. |

Standalone paths and IK share the native execution slot with mobile grasping.
They return HTTP 409 while that slot is in use. Base translations and point
clouds use metres, base yaw and revolute joints use radians, and the first
Fetch joint is the torso lift in metres.

**Whole-body plan.** Keep the arm tucked and move the base 0.18 m.

```bash
curl -fsS "${PLANNER_URL}/v1/motion/whole-body" \
  -H 'Content-Type: application/json' --data '{
    "start_base": [0, 0, 0],
    "goal_base": [0.18, 0, 0],
    "start_arm": [0.296, 1.325, 1.398, -0.229, 1.717, -0.001, 1.66, 0.008],
    "goal_arm": [0.296, 1.325, 1.398, -0.229, 1.717, -0.001, 1.66, 0.008],
    "obstacles": [],
    "planner": "rrtc"
  }'
```

`planner` also accepts `fcit_wb`. For either planning or IK, pass obstacle
clouds as `{"points": <ArrayPacket>, "radius_m": 0.03}` entries in
`obstacles`. Build an `ArrayPacket` with `encode_array` from
[`protocol/codec.py`](protocol/codec.py) using an `(N,3)` float32 or float64
world-coordinate array and call `.model_dump(mode="json")` on the packet.

**Goal IK.** This gripper pose comes from forward kinematics of the shipped Fetch
URDF at the corresponding base and arm state.

```bash
curl -fsS "${PLANNER_URL}/v1/ik" \
  -H 'Content-Type: application/json' --data '{
    "base": [0.13, -0.07, 0.21],
    "seed_arm": [0.296, 1.325, 1.398, -0.229, 1.717, -0.001, 1.66, 0.008],
    "goal_xyz": [0.21401345, -0.18349959, 1.03217613],
    "goal_xyzw": [0.51945647, -0.44333366, 0.57307100, 0.45300096],
    "obstacles": []
  }'
```

**Grasp detection.** Use aligned image files from one RGB-D observation. The
depth input is a 16-bit PNG in millimetres, `target-mask.png` uses instance ID
1 for the target, and `intrinsics.json` contains the camera's calibrated 3×3
matrix or nine row-major values.

```bash
python - <<'PY' | curl -fsS "${PLANNER_URL}/v1/grasp-detection" \
  -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path

def png(name):
    return base64.b64encode(Path(name).read_bytes()).decode("ascii")

print(json.dumps({
    "detector": "graspnet",
    "input_mode": "rgbd",
    "image_rgb": png("rgb.png"),
    "image_depth": png("depth-mm.png"),
    "segmap": png("target-mask.png"),
    "K": json.loads(Path("intrinsics.json").read_text()),
    "segmap_id": 1,
}))
PY
```

With `input_mode: "point_cloud"`, send `full_pc` and `segment_pc` as
camera-frame `[x,y,z]` arrays in metres. The selected detector must expose
`/sample_grasp_with_context`. For either input mode, choosing
`detector: "contactdiffusion"` requires a calibrated `base_from_camera` 4×4
transform from the optical camera frame to the Z-up Fetch base. Returned grasp
poses remain in the optical camera frame.

### Mobile-grasp WebSocket

The Mac [session client](local/session.py) runs this protocol when you select
**Run grasp** in the browser. Custom simulator clients can connect to
`ws://127.0.0.1:18769/v1/mobile-grasp` and send a version 1 start message.
Use the current simulator's actor name, segmentation ID, measured world target
position, and base-joint metadata.

```json
{
  "type": "start",
  "version": 1,
  "run_id": "e0d4c40d-2a76-4821-9a7b-304a2b64ef41",
  "scene_id": "scene_7",
  "task_id": 0,
  "target_actor": "ycb_target",
  "target_xyz": [1.2, -0.4, 0.85],
  "method": "default",
  "detector": "graspnet",
  "max_attempts": 5,
  "replanning": true,
  "dynamic_obstacles": false,
  "base_joint_names": ["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"],
  "base_qpos_offset": [0, 0, 0],
  "target_segmentation_id": 15,
  "map_source": "auto"
}
```

Execute each incoming `command` against the simulator and reply with its
`run_id` and `seq`. For example, when the service sends
`{"type":"command","run_id":"e0d4c40d-2a76-4821-9a7b-304a2b64ef41","seq":1,"op":"get_base_pose","args":{}}`,
reply with
`{"type":"ack","run_id":"e0d4c40d-2a76-4821-9a7b-304a2b64ef41","seq":1,"ok":true,"result":[0,0,0]}`,
using the actual base pose. Failed acknowledgements use `ok: false` and an
`error` string. Sensor snapshots send aligned RGB, metric depth and optional
segmentation as array packets, plus camera intrinsics and joint states. The
server sends `heartbeat` messages approximately every five seconds. The client
can send `cancel` with the run ID. A completed run sends `finished` with
`planner_success`, `planner_message`, and the selected map source. Protocol
or runtime failures send `error` with a message. Full message and command
shapes are in [`protocol/messages.py`](protocol/messages.py).

## Tests and existing launcher

Run the local protocol, session, and HTTP/WS tests from the repository root.
They cover the wire boundary with test workers.

```bash
python -m pytest demo/interactive/tests
```

Run the opt-in checks against the deployed native planner through SSH. Set
`GRASP_DEMO_DETECTOR_FIXTURE` to a JSON RGB-D request with a graspable target
to include real detector inference. The test accepts
`GRASP_DEMO_REMOTE_PORT` and `GRASP_DEMO_FORWARDED_PORT` overrides and chooses
a free local forwarded port by default.

```bash
GRASP_DEMO_SSH_HOST=lab-5090 python -m pytest demo/interactive/tests/test_ssh_integration.py
```

The [Linux-hosted browser demo](../../README.md#browser-grasp-demo) uses
`pixi run grasp-demo` and still serves its own browser and simulator at
`127.0.0.1:8765`.
