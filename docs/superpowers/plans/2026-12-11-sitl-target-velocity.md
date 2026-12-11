# SITL Target Constant XY Motion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add user-configurable constant Gazebo world X/Y velocity for the red SITL homing cylinder.

**Architecture:** A Gazebo Classic model plugin will set the target link's world-frame XY velocity on each simulation update. The SITL launcher will validate and pass `--target-vx`/`--target-vy` into the container, where a small Python renderer writes those values into a temporary copy of the target SDF before spawning it.

**Tech Stack:** Bash, Python 3, Gazebo Classic C++ model plugin, pytest.

**Spec:** [2026-12-11-sitl-target-velocity-design.md](../specs/2026-12-11-sitl-target-velocity-design.md)

## Global Constraints

- Interpret values as finite metres per second in Gazebo world X/Y; default each to zero so existing runs remain stationary.
- Use a native Gazebo model plugin to apply horizontal velocity while preserving target height.
- Preserve the existing target spawn point and zero-velocity behavior.
- Do not change the offline RotorPy example, homing guidance policy, target speed limits, or target path/bounds.

## Review Focus

- Omitted velocity flags must preserve the stationary target; test the generated SDF defaults.
- Negative and mixed-sign velocities must retain their signs in the generated plugin configuration; test both axes.
- Malformed, NaN, or infinite values must be rejected before Gazebo starts; test the renderer's input validation.
- Large finite velocities must be passed through without clipping because the design defines no speed cap; test the generated plugin parameters.
- The target must retain its spawn height while the plugin controls only horizontal velocity; test model/plugin SDF configuration and verify in SITL when available.

---

### Task 1: Add target motion plugin and SDF configuration

**Files:**
- Create: `gazeboModels/homing/target_velocity_plugin.cpp`
- Modify: `gazeboModels/homing/target_cylinder.sdf`
- Test: `tests/test_gazebo_homing_target.py`

**Interfaces:**
- Consumes: plugin parameters `velocity_x_m_s` and `velocity_y_m_s` from the target model SDF.
- Produces: a Gazebo Classic `ModelPlugin` that applies those world-frame velocities to the target link on every world update.

- [ ] **Step 1: Add a failing SDF contract test**

Add a test asserting that the cylinder is non-static, remains at a 1.5 m centre height after spawn, has gravity disabled on its link, and references `libhoming_target_velocity.so` with zero-valued velocity parameters.

- [ ] **Step 2: Run the focused test**

Run: `pytest tests/test_gazebo_homing_target.py -q`
Expected: FAIL because the target SDF does not yet include the movable plugin configuration.

- [ ] **Step 3: Implement the Gazebo plugin and update the SDF**

Create a model plugin that reads both SDF velocity parameters, obtains the `link` element, and sets its world-frame linear velocity to `(vx, vy, 0)` on each world update. Make the model dynamic, disable link gravity to preserve altitude, and retain the existing visual/collision geometry.

- [ ] **Step 4: Run the focused test**

Run: `pytest tests/test_gazebo_homing_target.py -q`
Expected: PASS with the existing geometry and spawn-height checks intact.

### Task 2: Wire launcher flags, SDF rendering, and documentation

**Files:**
- Create: `Dockerfiles/render_homing_target.py`
- Modify: `Dockerfiles/run_hummingbird_sitl.sh`
- Modify: `Dockerfiles/sitl_hummingbird_run.sh`
- Modify: `README.md`
- Modify: `UPDATES.md`
- Test: `tests/test_gazebo_homing_target.py`

**Interfaces:**
- Consumes: `--target-vx <m/s>` and `--target-vy <m/s>` on `run_camera_homing_sitl.sh`, passed as `HOMING_TARGET_VX` and `HOMING_TARGET_VY` to the container.
- Produces: `render_target_sdf(source_path: Path, destination_path: Path, velocity_x_m_s: float, velocity_y_m_s: float) -> None`, which validates finite numeric values and writes a configured temporary SDF.

- [ ] **Step 1: Add failing renderer and velocity validation tests**

Test that omitted CLI values render as zero, positive/negative values and large finite values are preserved on the plugin tags, and malformed, NaN, or infinite values are rejected.

- [ ] **Step 2: Run the focused tests**

Run: `pytest tests/test_gazebo_homing_target.py -q`
Expected: FAIL because the renderer and launcher options do not exist.

- [ ] **Step 3: Implement renderer and launcher wiring**

Add the two flags to `run_hummingbird_sitl.sh`, default each to `0`, reject non-finite/non-numeric values, and pass them into the container for homing runs. In the SITL runner, compile the plugin from the mounted repository source, add its output directory to `GAZEBO_PLUGIN_PATH`, render a temporary SDF using the validated values, and spawn that generated file. Keep plugin compilation and target rendering inside the existing homing-only branch.

- [ ] **Step 4: Document usage and record the feature**

Add a concise launcher example to `README.md` and add a `4.16.0` feature entry at the top of `UPDATES.md`.

- [ ] **Step 5: Run focused tests and syntax checks**

Run: `pytest tests/test_gazebo_homing_target.py -q`
Expected: PASS.

Run: `bash -n run_camera_homing_sitl.sh Dockerfiles/run_hummingbird_sitl.sh Dockerfiles/sitl_hummingbird_run.sh`
Expected: exit code 0.

When the simulator image and display are available, compile the plugin in the image and run one stationary and one nonzero-velocity SITL launch to confirm zero-default behavior and constant horizontal movement.
