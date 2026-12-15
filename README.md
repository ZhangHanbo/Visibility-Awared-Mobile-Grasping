# Visibility-Awared Mobile Grasping in Dynamic Environments

### 📰 News — 🎉 Our live demo is now on [RoboMesh](https://robomesh.ssilabs.org/webapp/)!

Drive the mobile-grasping robot **right in your browser** — click an object, say _"grasp it,"_ and watch it navigate, perceive, and pick in real time. No install required. **→ [Try it online](https://robomesh.ssilabs.org/webapp/)**

> **Paper:** *Visibility-Aware Mobile Grasping in Dynamic Environments*
>
> This repository contains the code for our visibility-aware mobile grasping framework that enables a Fetch robot to grasp objects in cluttered, dynamic environments by jointly reasoning about base placement, arm planning, and active perception.

The public project/environment name is `mobile_grasping_in_dynamic`. The Python
import package is currently `grasp_anywhere`; keep that import path when running
the scripts in this repository.

## Prerequisites

- **OS:** Ubuntu 20.04
- **ROS:** Noetic (for Gazebo / real robot). The Noetic python bindings are also
  provided by the pixi environment for the simulation path (the robot code imports
  them at module load).
- **CUDA:** 12.4
- **Python:** 3.11 (provided by the pixi environment)
- **[pixi](https://pixi.sh):** the only tool you need — it creates the environment
  and compiles the native modules. (The legacy `env.yml` Conda flow is kept for
  reference but is no longer required.)
- **VAMP:** the motion planner source is vendored under `third_party/vamp` and is
  built automatically by `pixi install`.
- **TRAC-IK:** no ROS `trac_ik_python` needed — a self-contained pybind11 build is
  vendored under `third_party/pytracik` and compiled by `pixi install`.

ROS-side dependencies used by the real-robot code include `rospy`, `tf`,
`tf2_ros`, `cv_bridge`, `actionlib`, `sensor_msgs`, `geometry_msgs`,
`trajectory_msgs`, `move_base_msgs`, `control_msgs`, `nav_msgs`, and `std_msgs`.
Source the ROS workspace before running ROS/Gazebo or real-robot scripts.

## Installation

The environment is managed entirely by [pixi](https://pixi.sh). A single
`pixi install` creates the environment, installs the Python/ML stack and the ROS
Noetic bindings, and compiles the three native modules — `pytracik`
(third_party/pytracik), `vamp` (third_party/vamp), and `ikfast_fetch`. The two
CMake modules are built by scikit-build-core, which pulls `cmake`+`ninja` from
PyPI; their C/C++ dependencies (orocos-kdl, nlopt, eigen) come from the pixi
environment.

### 1. Create the environment (installs deps + builds the native modules)

```bash
pixi install
```

### 2. Download pre-computed resources

Large resource files (capability map, reachability map, etc.) are not stored in the
repository:

```bash
bash scripts/download_resources.sh
```

The downloader uses this Dropbox folder by default:

```text
https://www.dropbox.com/scl/fo/yeveh1m76nym7wmlhbxoi/AB4reJ9F-whSZU11mxRGI38?rlkey=4hmjou7evrhlql4tk4npvlyrr&st=ifn7asma&dl=1
```

To mirror the resources elsewhere, set `MOBILE_GRASPING_RESOURCE_URL` to a
compatible archive download URL.

### 3. Download ManiSkill assets (for simulation)

```bash
pixi run download-assets
```

### 4. Validate the environment

```bash
pixi run smoke     # imports pytracik/vamp/ikfast, solves TRAC-IK, builds a ManiSkill scene
```

Run any command inside the environment with `pixi run <cmd>`, or open a shell with
`pixi shell`. (The legacy Conda flow — `conda env create -f env.yml` + `pip install -e .`
+ a manual IKFast build — is still described by `env.yml` but is no longer required.)

## Third-Party Planner

VAMP is required for whole-body motion planning and is vendored in this
repository under `third_party/vamp`. Build or install that local copy following
its README, and ensure the Python module is importable as `vamp` in the active
environment.

We thank the original VAMP project and its authors for the motion planning
library used by this codebase.

## External Services

Perception services (GraspNet, OWL-ViT, SAM) are provided as a git submodule
under [`third_party/perception_services`](third_party/perception_services/README.md).
See its README for setup and launch instructions.

| Service   | Default URL            | Description                    |
|-----------|------------------------|--------------------------------|
| GraspNet  | `http://localhost:4003` | 6-DOF grasp pose prediction   |
| ContactDiffusion | `http://127.0.0.1:4004` | Opt-in Fetch grasp detection |
| OWL-ViT   | `http://localhost:4000` | Open-vocabulary object detection |
| SAM       | `http://localhost:4001` | Segment Anything mask prediction |

Service URLs are configured in the YAML config files under the `services` section:

```yaml
services:
  graspnet_url: "http://localhost:4003"
  owl_url: "http://localhost:4000"
  sam_url: "http://localhost:4001"
```

### Grasp detection APIs

All five schedulers call `predict_grasps` with RGB-D and a target mask. Python
callers can select any of these `GraspingConfig.mode` values.

| Mode | HTTP route | Request fields |
|------|------------|----------------|
| `depth_segmentation` | `POST /sample_grasp` | PNG/base64 `image_rgb`, `image_depth` in mm, and `segmap`, row-major `K`, and `segmap_id` (1 for the client) |
| `pointcloud_segmentation` | `POST /sample_grasp_with_context` | Camera-frame XYZ arrays `full_pc` and `segment_pc` in metres |
| `pointcloud_zoom_segmentation` | `POST /sample_grasp_with_context` | Camera-frame XYZ arrays after the client's zoom, crop, and target densification |

The Python API accepts depth in metres and returns `(poses, scores)` with shapes
`(N, 4, 4)` and `(N,)`, ranked by descending score. The server returns the poses
as `pred_grasps_cam` in the camera optical frame. The client reverses the zoom
transform when applicable. Service errors propagate and an empty successful
prediction returns empty arrays.

The Contact-GraspNet server pinned by `third_party/perception_services` exposes
the depth and health routes. ContactDiffusion also supports both point-cloud
modes through `/sample_grasp_with_context`.

### Use ContactDiffusion for Fetch

Run the service in the ContactDiffusion environment. Provide the exported
parallel-jaw checkpoint trained for two contacts and its matching observation
preprocessor. Both artifacts come from the parallel-jaw training pipeline. The
published `contactdiffusion-v7.pt` weights are for the five-contact O30i hand.
Use a ContactDiffusion checkout containing `fetch_service.py`.

```bash
python -m pip install -r requirements-fetch.txt
python fetch_service.py \
    --checkpoint /path/to/two-contact.pt \
    --preprocessor /path/to/checkpoint_preprocessing.py
```

Add `contactdiffusion_url` to `services` in the Visibility config you run. This
URL takes precedence over `graspnet_url`. Optionally set `grasp_timeout` in
seconds. It defaults to 120 for ContactDiffusion and 30 for GraspNet.

```yaml
services:
  contactdiffusion_url: "http://127.0.0.1:4004"
  grasp_timeout: 120
  owl_url: "http://localhost:4000"
  sam_url: "http://localhost:4001"
```

After editing `grasp_anywhere/configs/maniskill_fetch.yaml`, run one task to
check the service from the benchmark.

```bash
pixi run python experiments/run_maniskill_benchmark.py \
    --config grasp_anywhere/configs/maniskill_fetch.yaml \
    --scenes scene_0 --task-ids 0 --parallel --num-processes 1 -g 0
```

ContactDiffusion requires a calibrated `base_from_camera` 4×4 transform from the
camera optical frame into the Z-up Fetch base frame. The schedulers provide it
from the same robot state used for the depth capture. Direct Python callers pass
it to `predict_grasps`. The client uses ContactDiffusion's geometric ranking
and accepts zero scores. The confidence cutoff for zoomed point clouds applies
only to GraspNet scores. The ContactDiffusion HTTP response also includes
`contact_pts`, the two camera-frame contacts for each grasp.

## Gazebo / ROS Setup

For the Gazebo digital twin environment, set up the [rls-digital-twin](https://github.com/AdaCompNUS/rls-digital-twin) project following its [installation guide](https://github.com/AdaCompNUS/rls-digital-twin/blob/main/INSTALL.md).

Then, in separate terminals (source your ROS workspace first):

```bash
# Terminal 1: Launch simulation
roslaunch low_level_planning rls_env.launch

# Terminal 2: Start whole-body controller
roslaunch fetch_drivers whole_body_controller.launch controller_type:=mpc
```

## Quick Start

### Mac interactive demo with remote planning

Run the simulator and browser on the Mac and use an SSH tunnel to a Linux or
WSL planner host. The demo supports mobile grasping, standalone whole-body
planning, and goal IK with local execution and replay.
[Setup, launcher commands, and API examples](demo/interactive/README.md).

### Browser grasp demo

Run the demo on the Linux NVIDIA machine hosting ManiSkill. Install the Pixi
environment, download the ReplicaCAD and YCB assets and planning maps using the
installation commands above, and install FFmpeg with the `libx264` encoder.
Start the Contact-GraspNet service on port 4003, then launch the demo from this
repository:

```bash
pixi run grasp-demo
```

Open [the local demo](http://127.0.0.1:8765). When running the simulator on a
remote machine, forward the app port before opening the same URL locally:

```bash
ssh -N -L 8765:127.0.0.1:8765 <gpu-host>
```

The demo defaults to the visibility-aware planner, Contact-GraspNet, and the
strawberry in `scene_7`. Load the preview, select a target from the catalog,
and optionally click a clear floor or furniture surface to move it. The
displayed XYZ shows the resulting target pose in metres. Choose a planner,
detector, and advanced options, then run the task. The scene and Fetch head
camera appear live. Each run saves its settings, outcome, and video to
`results/grasp_demo/<run-id>/`.

Automatic map selection uses the scene's canonical point cloud when present
and live depth otherwise. Use **Canonical map** to require a benchmark map or
**Live depth** to use the robot's observations alone. The result records which
map source was used. The optional ContactDiffusion detector needs the
two-contact service described above. Override detector addresses or the
FFmpeg path with `pixi run grasp-demo --help`.

### ManiSkill (Simulation)

```bash
pixi run run-benchmark
# equivalently:
pixi run python experiments/run_maniskill_benchmark.py \
    --config grasp_anywhere/configs/maniskill_fetch.yaml \
    --benchmark resources/grasp_benchmark.json
```

For an unknown-scene rerun, select live depth and point the runner at a
compatible set of kinematic maps. The example runs all 400 static tasks with
one repeat seed.

```bash
python -m experiments.run_maniskill_benchmark \
    --config grasp_anywhere/configs/maniskill_fetch.yaml \
    --map-source live_depth --maps-dir /path/to/maps --seed 0 \
    --minimum-lift-m 0.10 --command-lift-m 0.12 --headless \
    --run-dir results/replication/seed-0/static
```

Use `grasp_anywhere/configs/maniskill_fetch_dynamic_easy.yaml` and a separate
run directory for the moving-obstacle condition. This evaluates the 10 cm
criterion as a rise from the settled object center sustained during the
monitored hold. The 12 cm motion command gives the controller clearance
margin. The runner checkpoints each trial and can resume the same inputs in
the same directory with `--resume`. Table I aggregates five repeats.
[Paper protocol and results](https://arxiv.org/html/2605.02487v5#S5.SS2)

### Gazebo (ROS)

After launching the simulation and controller (see above):

```bash
python examples/grasp_anywhere_real_demo.py
```

### Real Robot

```bash
python experiments/run_real_robot.py \
    --config grasp_anywhere/configs/real_fetch.yaml
```

## Benchmark

### Run the Benchmark

Single run with GPU selection and optional trajectory saving:

```bash
python experiments/run_maniskill_benchmark.py \
    --config grasp_anywhere/configs/maniskill_fetch.yaml \
    --benchmark resources/grasp_benchmark.json \
    -g 0,1 -p -t
```

Run a specific scheduler via the helper script:

```bash
# Usage: ./scripts/run_benchmark.sh <scheduler_type> <gpus> [extra_args]
./scripts/run_benchmark.sh nav_manip 0,1 "-p -t"
./scripts/run_benchmark.sh closed_loop 2,3 "-p -t"
```

### Parallel / Continuous Benchmarking

Automatically allocate GPUs and run multiple experiments in parallel:

```bash
./scripts/run_continuous_benchmark.sh
```

### Trigger Distance Experiment

Sweep dynamic obstacle trigger distances (0.5 m -- 3.0 m) with repeated trials:

```bash
# Uses GPUs 0,1,2,3 by default
./scripts/run_trigger_distance_experiment.sh

# Or specify GPUs
./scripts/run_trigger_distance_experiment.sh 2,3,4,5
```

## Configuration

All configuration is done through YAML files in `grasp_anywhere/configs/`:

| Config | Description |
|--------|-------------|
| `maniskill_fetch.yaml` | ManiSkill simulation — our method (default scheduler) |
| `real_fetch.yaml` | Real Fetch robot |
| `maniskill_fetch_closed_loop.yaml` | Closed-loop baseline (prepose-grasp loop only) |
| `maniskill_fetch_nav_prepose.yaml` | Nav-Prepose baseline (decoupled nav + prepose sampler) |
| `maniskill_fetch_baseline_sequential_scheduler.yaml` | Sequential baseline |
| `maniskill_fetch_baseline_nav_manip.yaml` | Nav-Manip baseline |
| `maniskill_fetch_baseline_no_velocity.yaml` | No-velocity-awareness ablation |
| `maniskill_fetch_trigger_*.yaml` | Trigger distance sweep (0.5 m -- 3.0 m) |

Key configuration sections:

- **`planning`** — scheduler type, manipulation radius, replanning, ICP refinement, map paths
- **`services`** — GraspNet or ContactDiffusion, OWL-ViT, and SAM server URLs
- **`gaze`** — gaze optimizer parameters (lookahead, decay, joint priorities)
- **`monitor`** — contact force threshold, hold duration, slip tolerance
- **`benchmark`** — dynamic challenge flags, trigger distance
- **`debug`** — visualization and debug flags

## Project Structure

```
grasp_anywhere/
├── grasp_anywhere/          # Main package
│   ├── benchmark/           # Benchmark runners and critics
│   ├── checker/             # Occlusion and collision checkers
│   ├── configs/             # YAML configuration files
│   ├── core/                # Schedulers (default, sequential, nav-manip, nav-prepose, closed-loop)
│   ├── data_collector/      # Trajectory and visualization data collection
│   ├── dataclass/           # Data structures (reachability maps, configs)
│   ├── envs/                # Environment wrappers (ManiSkill, Gazebo, real)
│   ├── grasping_client/     # GraspNet, OWL-ViT, SAM client interfaces
│   ├── observation/         # Scene maintenance, gaze optimizer
│   ├── planning/            # Motion planning (VAMP integration)
│   ├── robot/               # Fetch robot interface, IK solvers
│   ├── samplers/            # Pre-pose and base samplers
│   ├── stage_planners/      # Stage planners (grasp, prepose, place, etc.)
│   └── utils/               # Utilities (perception, visualization, logging)
├── examples/                # Example scripts for each environment
├── experiments/             # Benchmark and evaluation scripts
├── tools/                   # Offline tools (visualization, map building)
├── resources/               # Robot URDF, collision models, config maps
├── third_party/             # Vendored third-party source dependencies
└── scripts/                 # Setup and benchmark runner scripts
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{hu2025visibility,
  title={Visibility-Aware Mobile Grasping in Dynamic Environments},
  author={Hu, Tianrun and Xiao, Anxing and Hsu, David and Zhang, Hanbo},
  year={2025}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
