# Go2 3DGS Image-Goal Navigation

## 课程作业最终版

从 [技术报告](docs/Go2%203DGS%20长距离图像目标导航改进技术报告.md) 阅读算法、消融与局限。[并排演示](docs/final/go2-22101-5.mp4) 使用同一起点和目标照片。[逐例成绩](docs/final/results.jsonl) 和 [统计表](docs/final/summary.json) 可直接核对。环境准备见 [复现教程](docs/复现教程.md)，前两轮方案及实验见 [阶段归档](docs/archive/)。

可在浏览器打开[离线报告](docs/report.html)。80 条标准路线中，A4 成功 74 次，最终版成功 70 次。若同时要求全程无障碍接触，则分别成功 54 和 61 次。

在项目根目录执行以下命令。同一 seed 和 case 的三个版本使用相同的 5–8 m 路线。最终版使用独立配置和已有的成对训练权重。首次构建密集索引会花费较长时间，缓存位于 `runs/atlas/`。

```bash
# 原版
bash scripts/run_go2_sim.sh --long --seed 22101 --case 5 --start
# 第二阶段 A4，在 80 条标准路线中总成功数最高
bash scripts/run_go2_sim.sh --long --review --dense --checkpoint assets/gsnav/paired_policy.pt --seed 22101 --case 5 --start
# 最终版，观察启动消歧
bash scripts/run_go2_sim.sh --config config/final.json --seed 22101 --case 5 --start
# 无窗口验证末端微调
bash scripts/run_go2_sim.sh --config config/final.json --seed 22101 --case 0 --headless
# 测试
bash scripts/python.sh -m unittest discover -s tests -q
```

判分需同时满足控制器完成停车和真实终距不超过 0.22 m。外部照片没有拍摄位置标签，只能检查到估计投影点的距离。下文保留原工程说明和默认配置。

## Overview

This project implements image-goal navigation for a Unitree Go2 quadruped using a prebuilt **3D Gaussian Splatting (3DGS) map**. Given a goal photo of a single-floor indoor scene, the robot estimates its pose from live RGB-D observations and odometry, then combines global route planning with a learned local policy to reach the vicinity of the photo's capture location.

The project includes 3DGS rendering, visual localization, path planning, MuJoCo quadruped simulation, data collection, and local policy training. A prepared scene, example goal images, and pretrained policy weights are included.

## Installation

### Requirements

- Linux
- Python 3.10
- An NVIDIA GPU and drivers compatible with CUDA 12.8
- Tk and EGL for desktop simulation

Run the following commands from the project root. Keep the directory name `go2_gs_image_nav` so the launch scripts can import the Python package.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-repro.txt
bash scripts/setup.sh
```

Check the environment, map assets, and policy weights.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
```

## Simulation

The `assets/` directory contains the 3DGS scene, localization reference data, Go2 simulation model, and pretrained policy weights. Launch the simulator from the bundled indoor starting pose.

```bash
bash scripts/run_go2_sim.sh
```

Open a goal image or click a traversable location on the map, then click **Start / Resume**. The window shows the goal photo, live RGB, current subgoal image, and navigation trajectory. You can pause or reset from the window or exit with Ctrl+C in the terminal.

The simulator loads the navigation policy from `assets/gsnav/policy.pt`. It renders RGB-D from the Go2 camera pose using the recorded D435i calibration. Its sensor model adds motion blur during turns, exposure variation, structured depth dropout, and accumulated odometry drift.

The window shows accepted visual updates, failed image matches, and rejected pose corrections. During tracking, the pose estimate continues to use odometry when a match fails or a correction is rejected. The window shows the remaining distance from both the tracker estimate and the MuJoCo pose. The navigation controller uses the tracker estimate.

- **`--goal`** loads a supplied photo such as `assets/examples/humanoid/goal.png`.
- **`--start`** starts navigation automatically with a supplied or sampled goal.
- **`--headless`** runs the same simulation loop in the terminal.

## Navigation Pipeline

The navigation stack combines visual localization, global route planning, and learned local control.

```mermaid
flowchart TD
    Photo["Goal photo"] --> Pose["Visual localization and pose fusion"]
    Map["Prebuilt 3DGS map"] --> Pose
    Map --> Grid["Traversability grid"]
    RGBD["Live RGB-D"] --> Pose
    Odom["Odometry"] --> Pose
    Pose --> Route["Global route planning"]
    Grid --> Route
    Route --> Subgoal["Local subgoal selection"]
    Subgoal --> Render["3DGS subgoal image rendering"]
    Map --> Render
    Render -->|"Subgoal RGB"| Policy["Local navigation policy"]
    RGBD -->|"Last four RGB-D frames"| Policy
    Policy -->|"Candidate action scores"| Action["Action selection"]
    Route --> Action
    Action -->|"Forward and yaw velocity"| Go2["Go2 motion control in MuJoCo"]
    Go2 --> Sensors["Simulated sensors"]
    Map --> Sensors
    Sensors --> RGBD
    Sensors --> Odom
```

| Module | Implementation | Responsibility |
| --- | --- | --- |
| Map and rendering | [map.py](map.py), [rendering.py](rendering.py) | Load the 3DGS map and render RGB-D from a camera pose. |
| Visual localization | [localization.py](localization.py), [gsnav/atlas.py](gsnav/atlas.py), [navigator.py](navigator.py) | Match reference images, estimate camera poses, and fuse visual estimates with odometry. |
| Global planning | [navigation_map.py](navigation_map.py), [visual_route.py](visual_route.py) | Build the traversability grid and plan routes with clearance constraints. |
| Subgoal generation | [gsnav/guide.py](gsnav/guide.py) | Select and update a nearby subgoal along the route. |
| Local policy | [gsnav/model.py](gsnav/model.py) | Process RGB-D history and a subgoal image to predict candidate actions and a short path. |
| Action selection | [gsnav/navigator.py](gsnav/navigator.py) | Rank policy actions using route guidance and turn continuity. |
| Simulated observations | [gsnav/sim_sensors.py](gsnav/sim_sensors.py) | Apply RGB-D disturbances and accumulate odometry error from simulated motion. |
| Simulation | [gsnav/live_sim.py](gsnav/live_sim.py), [gsnav/quadruped.py](gsnav/quadruped.py) | Run the navigation loop and execute velocity commands with the articulated Go2 model. |

The root-level `navigator.py` provides goal localization and pose fusion. `gsnav/navigator.py` connects those estimates to route planning, subgoal rendering, policy inference, and action selection.

### Local Navigation Policy

`TemporalPolicy` takes the four most recent RGB-D frames and the current subgoal RGB image. Images are resized to 96 × 72 before inference. The policy outputs candidate action probabilities, five short-horizon waypoints in the robot body frame, and a local distance prediction.

During simulation, the action selector combines the predicted probabilities with route progress and turn continuity. It returns forward velocity `vx` in m/s and yaw rate `wz` in rad/s. MuJoCo simulates physical contact with the scene. A leg can brush an obstacle and the control loop continues. A fall ends the run. The waypoint and distance predictions provide auxiliary training signals.

The simulation entry points are `Session.begin()`, which localizes the selected goal and the robot's starting pose and builds a route, and `Session.tick()`, which captures observations, updates the pose, runs the local policy, and advances the simulation. `Session.capture()` passes simulated RGB-D and odometry to the navigator. The desktop UI and headless mode share this loop. [Simulation loop](gsnav/live_sim.py) · [Desktop UI](gsnav/live_view.py)

## Configuration and Maps

The default configuration is [config/baseline.json](config/baseline.json).

| Configuration keys | Purpose |
| --- | --- |
| `map`, `prepared`, `camera` | 3DGS PLY path, map axes and metric scale, cache directory, and camera calibration. |
| `navigation_map` | Grid resolution, obstacle extraction, and body clearance. |
| `local_policy` | Subgoal lookahead and refresh distances, and stopping radius. |
| `rates`, `robot` | Control and observation rates and robot velocity limits. |
| `gsnav` | Localization, model, action selection, data collection, and training settings. |

```text
assets/
├── scan/               # Source 3DGS PLY
├── test2_corridor/     # Traversability grid and localization data
├── go2_sim/            # Go2 simulation model and locomotion assets
├── examples/           # Example goal images and camera intrinsics
└── gsnav/              # Navigation weights and expert demonstrations
```

The prepared scene stores the 2D traversability grid in `navigation.npz`, localization reference views and features in `views/`, and candidate views for render comparison in `gaussian_atlas.npz`.

To use a different map, create a scene configuration with the `configure` subcommand and build the scene cache with `prepare --config <config-file>`. The scene axes, metric scale, and camera calibration must match the prepared cache. [Scene configuration](gsnav/configure.py) · [Map preparation](prepare.py) · [Gaussian view cache](gsnav/atlas.py)

## Training

The simulator uses the temporal policy produced by supervised imitation learning on the bundled Go2 MuJoCo demonstrations.

1. **Expert demonstrations.** Go2 moves in MuJoCo while the collector renders RGB-D at its camera poses. The expert produces action distributions and short path labels in the robot body frame. The bundled demonstrations include separate training and validation splits.
2. **Policy training.** Train the temporal network from scratch on four RGB-D frames and a subgoal image. The objective combines action imitation, waypoint and distance supervision, and consistency across subgoal views rendered from the 3DGS scene.
3. **Policy publishing.** Train for 500 steps and publish the checkpoint with the lowest validation loss to `assets/gsnav/policy.pt`.

| File | Responsibility |
| --- | --- |
| [gsnav/collect.py](gsnav/collect.py) | Collect RGB-D observations and trajectories and assemble training labels. |
| [gsnav/expert.py](gsnav/expert.py) | Generate expert action labels from the map and subgoal. |
| [gsnav/train.py](gsnav/train.py) | Assemble observation histories and train the local policy. |
| [gsnav/pipeline.py](gsnav/pipeline.py) | Run the course training recipe and publish the simulator's policy. |

Episodes are stored in `episode_*.npz` files. The dataset manifest, `manifest.json`, lists the episodes and records the camera calibration for the dataset. `goal_index` associates each frame with its subgoal image. `action_distribution` and `waypoints` provide the action and path targets.

### Run Training

Run the course recipe from the project root. It reads expert demonstrations from `assets/gsnav/training/`.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli train
```

After training finishes, the command replaces `assets/gsnav/policy.pt`. Restart the simulator to load the trained policy.
