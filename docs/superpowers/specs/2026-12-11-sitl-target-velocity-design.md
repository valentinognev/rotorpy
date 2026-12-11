# SITL Target Constant XY Motion

## Intent
Let users move the red cylinder in the Gazebo SITL homing scene at a constant horizontal velocity.

## Goals
- Add `--target-vx` and `--target-vy` to `run_camera_homing_sitl.sh`.
- Interpret values as finite metres per second in Gazebo world X/Y; default each to zero so existing runs remain stationary.
- Use a native Gazebo model plugin to apply horizontal velocity while preserving target height.

## Non-goals
- Change the offline RotorPy example, homing guidance policy, target speed limits, or target path/bounds.

## Constraints
- The target currently comes from a read-only SDF and is static.
- Launcher values must reach a compiled and loaded plugin in the SITL container.
- Preserve the existing target spawn point and zero-velocity behavior.

## Approaches
- **Gazebo model plugin (selected):** motion runs natively in simulation and does not depend on periodic ROS service calls.
- **ROS `set_model_state` driver:** avoids a compiled plugin, but makes motion depend on an external update loop.
- **Initial SDF velocity only:** not dependable for maintaining constant speed over the run.

## Implementation decisions
- Compile the small plugin in the SITL container.
- Pass the requested velocity through a generated temporary SDF.
- Test argument validation and default/velocity wiring without requiring a live Gazebo instance.
