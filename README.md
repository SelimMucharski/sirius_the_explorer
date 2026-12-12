<div align="center">

# Sirius the Explorer

**Autonomous terrain search and object localization system for the European Rover Challenge**

ROS 2 Jazzy · Gazebo Harmonic · Nav2 · MoveIt 2 · YOLO26n-pose

![ERC Mars Yard in Gazebo](media/hero_erc2025.jpg)

</div>

---

The system lets the Sirius 2 rover autonomously find, localize and collect probes under the rules
of the Probing task of the European Rover Challenge (ERC). Three probes are placed at unknown
locations on a Mars Yard, a terrain that reproduces the surface of Mars, and the score depends on
how quickly the task is completed.

At the core of the system is a **belief map**: a grid of probabilities that a probe lies in each
terrain cell, updated with a Bayes filter from the camera images, using a detector model and
occlusion by the terrain. A **planner** uses it to choose the rover's next action so that it
maximizes the expected number of correct reports per second. The mission logic is a
**behavior tree** that covers search, approach to a candidate, verification, reporting and
grasping the probe.

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Search strategies](#search-strategies)
- [Packages](#packages)
- [Simulation worlds](#simulation-worlds)
- [Installation](#installation)
- [Usage](#usage)
- [Mission series](#mission-series)
- [Tests](#tests)

## Highlights

- **Belief map** with a detector model that accounts for detection probability, position error
  and false detections.
- **Terrain model** as a heightmap, with **2.5D visibility** of cells that includes occlusion by
  the terrain relief.
- **Probe detector** based on YOLO26n-pose, extended with **keypoint depth estimation**, which
  gives the position and axis of a probe from a single image.
- **Candidates and a reporting rule**: a report is made when the probability that a probe lies
  within 0.15 m of the estimate exceeds the threshold τ = 0.78 and the arm camera confirms the
  detection.
- **Search strategies**: three proposed strategies built on the belief map and two reference
  strategies, all sharing the same belief map, detector, candidates, reporting rule and behavior
  tree.
- **Grasping** the probe with the 6-DOF arm through MoveIt 2, after a close-range measurement.
- **Gazebo Harmonic simulation** with a model of the rover and several terrain variants.

<table>
  <tr>
    <td width="60%"><img src="media/detection_front.jpg" alt="Probe detection with the front camera"></td>
    <td width="40%"><img src="media/detection_wrist.jpg" alt="Probe detection with the arm camera"></td>
  </tr>
  <tr>
    <td align="center"><sub>Front camera: detection confidence and predicted distance</sub></td>
    <td align="center"><sub>Arm camera during a grasp</sub></td>
  </tr>
</table>

## Architecture

The mission package has a layered architecture. The **domain layer** holds the belief map,
detector model, visibility, terrain and travel time models, candidates, reporting rule and
strategies; it depends only on NumPy and SciPy, not on ROS. The **application layer** holds the
mission logic and the behavior tree, which talk to the outside world through abstract interfaces
(ports) for navigation, the manipulator and the observation source. The **infrastructure layer**
implements those ports: the ROS 2 node and the Nav2 and MoveIt 2 adapters. The detector and
search nodes are **lifecycle nodes**.

```mermaid
flowchart LR
    GZ[Gazebo<br/>cameras, drive, arm]
    GZ -- image --> FD[front camera<br/>detector]
    GZ -- image --> WD[arm camera<br/>detector]
    GZ -- depth --> OS[obstacle<br/>segmentation]
    FD -- detections --> PS[search node<br/>probe_search]
    WD -- detections --> PS
    OS -- obstacles --> NAV[Nav2]
    PS <-- goals, costmap --> NAV
    PS -- arm motions --> MG[MoveIt 2<br/>move_group]
    PS -- report, mission status --> OUT((reports))
```

The belief map during an example mission: observed terrain loses probability mass, and the probes
found (crosses) are reported.

![Belief map evolution](media/belief_evolution.png)

## Search strategies

All strategies differ only in how they choose the rover's next goal.

| Strategy | `strategy` | Next goal | Approach to a candidate |
|----------|------------|-----------|-------------------------|
| meander | `meander` | successive lanes covering the terrain (coverage path planning) | when P<sub>k</sub> > 0.5 |
| frontier exploration | `frontier` | quickest-to-reach view of unobserved cells | when P<sub>k</sub> > 0.5 |
| greedy | `greedy` | max. S, with the deferral cost | by S |
| greedy without deferral cost | `greedy` + `defer_cost:=false` | max. S, L = 0 | by S |
| receding horizon | `horizon` | max. J of a sequence of D observations (beam search) | by S |

- **Reference strategies.** *Meander* is the simplest coverage method; it ignores the belief map.
  *Frontier exploration* (after Yamauchi) drives to the position from which unobserved terrain is
  seen the soonest.
- **Greedy strategy.** Chooses between observing the terrain and approaching a candidate, using the
  expected number of correct reports per second (S). The **deferral cost** (L) penalizes leaving
  cheap observations near the rover behind; in mission series the variant without it is labeled
  `nodefer`.
- **Receding horizon strategy.** Evaluates sequences of D observations (D = 3 by default),
  updating the belief between them, executes the first action of the best sequence and replans.
- **`chase`** is an additional baseline: it drives to the nearest raw detection from the front
  camera without using the belief map, and explores like `frontier` when there is none.

## Packages

| Package | Contents |
|---------|----------|
| [`probe_search`](probe_search) | Belief map, terrain and visibility model, strategies, mission logic, search node, Nav2 and MoveIt 2 adapters |
| [`probe_search_interfaces`](probe_search_interfaces) | Probe report and mission status messages |
| [`probe_detector`](probe_detector) | Detector nodes for both cameras, probe pose decoder |
| [`probe_search_experiments`](probe_search_experiments) | Mission series, detector model calibration, grasp, drive and physics tests |
| [`probe_supervisor`](probe_supervisor) | Probe placement in the simulator |
| [`probe_supervisor_interfaces`](probe_supervisor_interfaces) | `SpawnRandomProbes` service |
| [`sirius_description`](sirius_description) | URDF model of the rover, manipulator and cameras |
| [`sirius_gazebo`](sirius_gazebo) | Simulation worlds, `ros2_control` configuration, simulation bringup |
| [`sirius_navigation`](sirius_navigation) | Nav2 configuration, obstacle segmentation from the depth camera, GNSS correction |
| [`sirius_moveit_config`](sirius_moveit_config) | MoveIt 2 configuration for the manipulator |
| [`sirius_teleop`](sirius_teleop) | Gamepad teleoperation: driving, arm jogging, gripper |

## Simulation worlds

Each yard comes in three variants: `base` (the world without rocks: terrain relief and texture
only), `medium` (the world with rocks: 3D boulders, stones, slabs and gravel) and `dense` (more
large rocks).

| `erc2025` | `erc2026` | `square` |
|:---:|:---:|:---:|
| ![ERC 2025](media/yard_erc2025.jpg) | ![ERC 2026](media/yard_erc2026.jpg) | ![30 x 30 m square](media/yard_square.jpg) |
| ERC 2025 Mars Yard | ERC 2026 Mars Yard, from the organizers' photogrammetric scan | Flat 30 x 30 m square |

Probes are placed randomly on traversable terrain with a fixed random seed, either lying on the
ground or stuck into it tip down.

## Installation

Requirements: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

```bash
mkdir -p ~/sirius_ws/src && cd ~/sirius_ws/src
git clone git@github.com:SelimMucharski/sirius_the_explorer.git
cd ~/sirius_ws
rosdep install --from-paths src --ignore-src -y
pip install ultralytics
colcon build --symlink-install
source install/setup.bash
```

## Usage

**Full mission** (simulator, Nav2, MoveIt 2, detectors, probes and the search node):

```bash
ros2 launch probe_search sim_episode.launch.py yard:=erc2025 level:=medium \
    strategy:=greedy seed:=1 headless:=false rviz:=true
```

Main arguments:

| Argument | Values | Default |
|----------|--------|---------|
| `yard` | `erc2025`, `erc2026`, `square` | `erc2025` |
| `level` | `base`, `medium`, `dense` | `base` |
| `strategy` | `greedy`, `horizon`, `meander`, `frontier`, `chase` | `greedy` |
| `defer_cost` | deferral cost in `greedy` | `true` |
| `horizon_depth` | horizon length D in `horizon` | `3` |
| `localization` | `ground_truth`, `gnss`, `none` | `ground_truth` |
| `count` | number of probes | `3` |
| `seed` | probe placement seed | `1` |
| `use_wrist` | verification and grasping with the arm camera | `true` |

**Rover simulation only**, with Nav2 and MoveIt 2:

```bash
ros2 launch sirius_gazebo sirius_sim.launch.py
```

**Gamepad teleoperation**:

```bash
ros2 launch sirius_teleop teleop.launch.py
```

The search node publishes the mission status, the probe reports and the belief map:

```bash
ros2 topic echo /probe_search/status
ros2 topic echo /probe_search/report
ros2 topic echo /probe_search/belief
```

<p align="center">
  <img src="media/path_meander.png" alt="Rover path with the meander strategy" width="600"><br>
  <sub>Rover path with the <code>meander</code> strategy on the traversability map: start
  (green dot) and three reported probes</sub>
</p>

## Mission series

A mission series restarts the simulator and the whole system for every variant (strategy, world)
and every probe placement seed, waits for the mission to end and shuts all processes down:

```bash
ros2 run probe_search_experiments run_series --out ~/series/strategies --seeds 1 2 3 4 5 \
    --variant greedy=strategy:=greedy \
    --variant nodefer='strategy:=greedy defer_cost:=false' \
    --variant meander=strategy:=meander
```

A supervising node records the mission events: reports and whether they are correct against the
true probe positions, the first time a probe appears in the frame, the first detection, grasps,
rover rollovers and the path. Each mission is saved to CSV and JSON files (`summary.json`, `status.csv`, `robot.csv`,
`probes.csv`), and
the series results go to `results.jsonl`.

The package also provides detector model calibration (`calib.launch.py`), a grasp test
(`grasp_test.launch.py`), drive tests (`drive_test.launch.py`, `drive_series`) and a physics test
(`physics_test.launch.py`).

## Tests

Unit and mission tests run without the simulator:

```bash
colcon test
colcon test-result --verbose
```
