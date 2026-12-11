# Updates

## 4.16.0 - Constant XY velocity for the SITL homing target

- `run_camera_homing_sitl.sh --target-vx VX --target-vy VY` moves the red Gazebo cylinder at a constant world-X/world-Y velocity in metres per second; omitted components default to zero.

## 4.15.2 - Fix real-Gazebo `offboard_lost`: crop detection before labeling

- Root cause (confirmed via live profiling in a real `px4-noetic-sim-ros` SITL run, headless): `HomingGuidance.update`'s detector (`pixels.py`'s `_components`) ran `ndimage.label`/`find_objects` over the *full* 2236x2236 Gazebo camera frame every tick, costing 0.2-0.9 s wall-clock -- far past the 0.5 s `PROPOSED_SETPOINT_EXPIRY_S` (`setpoint_stream.py`). The resulting stale setpoints made PX4 leave OFFBOARD, which `StartupGate` reports as `offboard_lost` after its 1.0 s grace period, ending the run before homing had meaningfully started. This exact failure mode was flagged twice before (4.13.1, 4.15.1) without a full fix.
- Fix: new `_candidate_crop()` in `pixels.py` computes the *exact* tight bounding box (via `.any(axis=0)`/`.any(axis=1)`, not approximate pooling/striding) of every pixel that could possibly pass `_red_mask`'s exact test (using the existing cheap int16 dominance prefilter, factored out as `_dominance_candidate_mask`), then runs `ndimage.label`/`find_objects` only on that crop (+4px padding). Mathematically identical to labeling the whole frame -- nothing outside the box could ever pass the exact test either -- with zero risk to small/thin-target detection. `_components` keeps using the *original* image's height/width (not the crop's) for the `clipped`/`max_area_fraction` checks, so a target abutting the crop edge but not the real frame edge is never misflagged.
- New regression tests in `tests/test_homing_pixels.py`: `test_candidate_crop_detection_matches_uncropped_detection_on_a_large_frame` (cropped vs. uncropped-reference equivalence), `test_candidate_crop_still_flags_a_true_frame_edge_target_as_clipped`, `test_candidate_crop_handles_no_candidates_and_an_image_wide_candidate`.
- Verified: full `tests/test_homing_*`/`test_gazebo_homing_*` suite (520 passed; the 6 remaining failures are pre-existing/unrelated -- stale `Results/camera_homing_gazebo.html` fixture, a Python 3.8 `dict |` syntax use, and a read-only-filesystem scratch-file check -- confirmed via isolated before/after comparison). Two consecutive real headless Gazebo SITL runs (`HEADLESS=1 ./run_camera_homing_sitl.sh`) with the fix both completed (`TARGET_REACHED`, one a direct hit) with no `offboard_lost`; per-tick detection dropped to roughly 0.2-0.45 s (`ndimage.label` cost now ~0.01 s; the remaining cost is the full-frame dominance prefilter itself, a smaller but still-present margin against the 0.5 s expiry).

## 4.15.1 - Angle-mode calibration: PX4 acceleration limits, measured hover thrust, e2e tests

- Root causes of the 4.15.0 Gazebo ground misses (from telemetry): (1) the angle law followed abrupt guidance velocity steps with unbounded acceleration (thrust to 0.14, vz 4 -> 10 m/s) while PX4's velocity mode clamps them; (2) `MPC_THR_HOVER` (0.28) is far from the airframe's real hover thrust (PX4 outputs about 0.36), and an attitude setpoint is open-loop in thrust.
- `attitude_setpoint` now clamps the tracking acceleration to PX4 `MPC_ACC_HOR`/`MPC_ACC_UP_MAX`/`MPC_ACC_DOWN_MAX` (read live, defaults 5/4/3). Velocity limits are deliberately not applied: PX4's `MPC_Z_VEL_MAX_DN` would make the nominal descent impossible.
- Tracker learns hover thrust from PX4 `ATTITUDE_TARGET.thrust` during the still startup hover (`HoverThrustEstimator`, median, plausibility-gated) and adopts it at the homing handover; falls back to `MPC_THR_HOVER` with a warning. Gains are printed at connect.
- New `tests/test_homing_angle_e2e.py` (`homing_e2e`, run with `-m homing_e2e`): attitude and rate flights through `Px4Cascade` stay in the measured envelope (miss 2.4 m, descent 2.9 m/s, speed 10 m/s), rate equals attitude, and `track_tau_s` 0.3-0.8 is a plateau (the acceleration limits dominate, so tau barely matters).
- Not verified in real Gazebo: with the machine loaded (load 9) the homing step ran at 0.6-0.7 s, beyond the 0.5 s setpoint expiry, so PX4 left offboard (`offboard_lost`, also seen in a velocity run) before a clean angle flight. The only completed angle runs: 23.7 m ground miss (acceleration limits only, hover 0.28). Re-run on an idle machine.

## 4.15.0 - Attitude and body-rate offboard commands for Gazebo homing

- `command_mode` (`examples/camera_homing.jsonc`) selects the Gazebo tracker's PX4 offboard setpoint: `"attitude"` (default, `SET_ATTITUDE_TARGET` quaternion + thrust), `"rate"` (body rates + thrust) or `"velocity"` (old behaviour). Bad values fail at config load; a tracker built without the key attribute stays velocity.
- New pure module `rotorpy/guidance/offboard_command.py`: `track_acceleration` -> `thrust_from_acceleration` -> `saturate_thrust` -> `thrust_to_attitude` (PX4 position-controller back half); rate mode adds `attitude_rate_setpoint`. Computed in PX4 estimator NED (yaw offset applied), gains read once from live PX4 with `GAINS` fallback; unknown `MPC_THR_HOVER` after retries drops to velocity mode.
- The 50 Hz publisher recomputes the setpoint from the freshest state; stale/missing/non-finite attitude or velocity sends nothing (counted in `_attitude_skips`, transmitted telemetry cleared). Startup and placeholder commands stay velocity.
- Offline `pid` controller (`runner.px4_command_from_homing`) feeds the same law through `Px4Cascade` attitude/rate tiers; telemetry ticks carry `command_mode` and the transmitted attitude/thrust/rates.
- Real Gazebo (HEADLESS, single run each): velocity `TARGET_LOST` miss 10.2 m (an earlier velocity run hit `offboard_lost` at startup); attitude `GROUND_MISS` 40.2 m; rate `GROUND_MISS` 73.2 m. Angle modes currently home worse than velocity in Gazebo and need tuning (`track_tau_s`, hover thrust); offline closed-loop e2e passes for both.

## 4.14.0 - Reduce `TARGET_LOST` on final approach: camera re-tilt, uncertainty cap, final-approach grace

Following 4.13.1's `TARGET_LOST` near final approach, investigated via real-Gazebo telemetry and
found two independent root causes plus a user-flagged propeller-visibility defect; fixed all three.

- **Camera re-tilt (reduces the blind spot)**: `forward_pitch_deg` 10&deg;&rarr;40&deg; and
  `upward_pitch_deg` -70&deg;&rarr;-40&deg; in `examples/camera_homing.jsonc`, with matching SDF
  `<pose>` pitch updates in `gazeboModels/hummingbird/hummingbird.sdf.jinja`
  (must stay radian-exact with the jsonc per `scene_consistency.py`'s runtime check). Both
  cameras now tilt 30&deg; further forward, narrowing the near-nadir gap between their two FOVs.
- **Propeller no longer in the upward camera's view**: at the new -40&deg; pitch the front rotor
  (2 of 4 rotors use `Gazebo/Red` material -- a real false-detection risk) fell inside the
  camera's 90&deg; FOV (verified analytically via `camera_geometry.project_ned_point` over each
  rotor disk). Fixed by raising the upward camera's mount 0.05 m above the rotor plane
  (`upward_camera_position_flu_m` `[0,0,0]`&rarr;`[0,0,0.05]`, SDF pose to match); re-verified
  zero rotor pixels project into frame at the new position+pitch.
- **Fix A (`pixels.py`'s `_observation`, uncertainty-inflation bug)**: `uncertainty_px` scaled
  linearly and unboundedly with a detected target's raw bounding-box extent, so a large,
  near-field, clipped (but genuinely confident) target could already exceed the 150 px abort
  threshold from its own last successful detection -- the very next missed frame aborted
  immediately via `max_track_uncertainty_exceeded`. Added `DetectorConfig.max_uncertainty_extent_px`
  (120.0) and bounded the extent term with it. Regression test:
  `tests/test_homing_pixels.py::test_large_near_field_clipped_target_uncertainty_stays_bounded`.
- **Fix B (final-approach prediction-gap grace)**: a genuine camera-geometry blind spot near
  nadir can cause several seconds of continuous target loss even with the re-tilt. Added an
  optional per-tick `max_prediction_gap_s` override to `TrackingStateMachine.update`/`_on_invisible`
  (`rotorpy/guidance/tracking.py`) and wired `HomingGuidance`/`homing_config.py` to double the
  gap bound during low-altitude (&le;20 m), confident (&ge;0.35 last-track confidence) final
  approach. The 0.35 threshold (not an initially-tried 0.6) is required because
  `pixels._observation` halves confidence for any clipped detection (ceiling ~0.5) -- exactly
  the large/near-field/clipped case Fix B targets -- found via e2e telemetry showing the gate
  never engaging at 0.6. Regression tests: `tests/test_tracking.py::test_per_tick_gap_override_*`,
  `tests/test_homing_detection_wiring.py::test_final_approach_grace_coasts_across_a_dropout_a_confident_clipped_lock_would_otherwise_abort`.
- Verified via multiple real `HEADLESS=1` Gazebo e2e runs: no more premature uncertainty-based
  aborts; the final-approach gap extension engages correctly (observed ~4.45 s coasted vs. the
  un-extended 2.0 s bound). `TARGET_LOST` can still occur when genuine occlusion exceeds even
  the extended ~4.0 s grace window -- a known, reduced-but-not-eliminated residual risk, not
  further tuned here. A separate 14.4 m lateral-miss `TIMEOUT` was also observed in one run
  (navigation/trajectory tuning, out of scope for this fix).
- Full `pytest` run in the `px4-noetic-sim-ros` container: 725 passed, the same 20 pre-existing
  failures as the 4.13.1 baseline (confirmed via `git stash` comparison), 0 regressions.

## 4.13.1 - Fix real-Gazebo `offboard_lost` from slow red-target detection

Ran the real-Gazebo e2e (`HEADLESS=1 ./run_camera_homing_sitl.sh`), which until now
had never been exercised end-to-end during this effort (per the reliability plan,
"No new Gazebo flight was run during planning"). It consistently failed a few
seconds into homing with `offboard_lost`: the 2236x2236 PX4 camera frames are much
larger than any synthetic test/harness fixture, and `pixels._red_mask` computed its
float64 dominance/saturation test over every pixel, taking 0.5-0.9s per detection
call (two cameras) against PX4's offboard-setpoint-stream grace window — so real
frames alone (no offline-harness substitute) revealed the defect. Root-caused with
`cProfile` instrumentation added around `HomingGuidance.update` in a scratch copy of
`Dockerfiles/camera_homing_tracker.py` (not committed); confirmed `_red_mask` was
~90% of per-tick cost via Gazebo's own recorded frames.

- **Fix (`rotorpy/guidance/pixels.py`'s `_red_mask`)**: prefilter on a cheap red-vs-max(green,blue)
  dominance test in the image's native dtype (int16 for uint8 input) before paying for the
  float64 saturation/dominance test, and only on the pixels that pass. Verified bit-for-bit
  identical masks against the original implementation on 6 real recorded Gazebo frames
  (`docker run ... pyulog`-free direct `_red_mask` comparison, see session). ~8x faster
  (0.16s vs 0.025s per 2236x2236 frame measured in-container); no change to `detect_target`'s
  public contract.
- After the fix, two full `HEADLESS=1` Gazebo e2e runs completed without `offboard_lost`,
  reaching a scored `RUN_OUTCOME` (`TARGET_LOST`, both runs) instead of crashing early.
  `TARGET_LOST` near final approach is a separate, pre-existing issue (the forward/upward
  camera pair has a blind spot roughly below the vehicle; the plan's "Decisions still to
  commission" section already flags unresolved reliability work) -- not introduced or fixed
  by this change, and out of scope here.
- Full `pytest` run in the `px4-noetic-sim-ros` container (the 8 files needing
  `gymnasium`/other deps missing from that image skipped): 721 passed, 20 pre-existing
  failures unchanged with or without this fix (unrelated missing deps/environment issues),
  0 regressions.

## 4.13.0 - Fix PN-lead field bug and harness camera/backprojection mismatch (Task 10)
**Supersedes 4.12.0's 0% campaign numbers** (stale; those were measured before both fixes below). Final campaign (seed 0, same default scenario): **nominal 94/100 success (94.0%, Wilson 95% CI 87.5-97.2%), stress 18/20 (90.0%, CI 69.9-97.2%)**, `non_finite_detected=False` throughout. Up from 0/120 (0%, CI 0.0-3.7%).

- **Fix 1 (reviewer-confirmed Task 7 defect, `homing.py`'s `_steer`)**: the PN-lead branch passed `TargetMotionEstimate.relative_velocity_ned` (vehicle-to-target closing rate; `-vehicle_velocity` for a stationary target) into `navigation.pn_lead_point`, instead of `target_velocity_ned` (the target's own ground velocity). Every prior unit test primed the estimator with a stationary vehicle, where the two fields are numerically identical, masking the bug. Fixed to pass `target_velocity_ned`. Regression tests (nonzero vehicle velocity, so the two fields actually differ): `tests/test_homing_vehicle_envelope.py::test_pn_lead_point_is_unchanged_for_a_stationary_target_with_a_moving_vehicle`, `::test_pn_lead_point_uses_the_target_own_velocity_not_the_vehicle_relative_rate`.
- **Residual, not fixed, reported honestly**: 5/100 nominal + 2/20 stress trials still miss, all `GROUND_MISS` on "accelerating" target-motion scenarios whose randomly-sampled speed happens to land at or near `PROPOSED_MAX_TARGET_SPEED_M_S`'s own 5.0 m/s envelope bound (the estimator correctly, and expectedly, flags `UNCERTAIN` right at that boundary; combined with a near-simultaneous forward-camera `TEMPORARY_LOSS` close to the target, the vehicle coasts into the ground at a 2.6-3.3 m miss, just outside the 1.5 m reach radius). This is a distinct, bounded edge-case interaction (envelope-boundary scenario sampling plus closest-approach camera behaviour), not further root-caused in this task; a natural next task.
- See `task-10-report.md` for the full investigation log (hypotheses, evidence, verdicts) and before/after campaign tables.

## 4.12.0 - Offline reliability harness and campaign tooling (plan Phase 9)
**Corrected by 4.13.0**: the "0% success" campaign numbers below were measured against
two bugs (a `homing.py` field bug and a harness camera/backprojection convention
mismatch) later fixed in Task 10; current numbers are 94%/90% (nominal/stress). Kept
here verbatim as the honest historical record of what Task 9 actually measured.
- New `rotorpy/guidance/validation/` package (truth-side; outside `tests/test_homing_truth_boundary.py`'s non-recursive `rotorpy/guidance/*.py` glob, pinned down by the new `tests/test_homing_validation_truth_boundary.py`): a closed-loop reliability harness that drives the *real* `HomingGuidance`/`TrackingStateMachine`/`TargetMotionEstimator`/`command_limits`/`SetpointStream` through a synthetic vehicle and camera instead of Gazebo/PX4.
- `validation/vehicle_model.py`'s `VehicleResponseModel`: first-order velocity/yaw tracking reusing `homing.track_acceleration`'s own tilt/upright-specific-force law, plus command latency and a pose history so the synthetic camera can render a deliberately stale ("captured", not "now") pose.
- `validation/target_world.py`'s `TargetMotionProfile` (stationary/crossing/approaching/receding/turning/accelerating, bounded by `homing_config`'s proposed target-motion envelope) and `MovingTargetWorldBuilder` (builds the surface-feature template once with the project's own generator, then rigidly translates it per tick -- no RNG on the hot path) so a moving target renders through the real `PinholeCamera` pinhole projection.
- `validation/faults.py`: named fault-injection windows (camera dropout, processing stall, stale telemetry, sim-clock pause/reset, recording-closer failure).
- `validation/harness.py`'s `run_trial` wires all of this to the real `scoring.TruthScorer`/`run_lifecycle.RunLifecycle`; `validation/harness_config.py` renders at a reduced-but-real resolution (600 px; cost is dominated by feature count, not pixel count) so hundreds of trials run in minutes offline.
- `validation/scenarios.py`/`stats.py`/`campaign.py`: fixed-seed nominal/stress trial generation, Wilson confidence intervals, failure-category counts, and a `python -m rotorpy.guidance.validation.campaign` CLI (`--quick` for a tiny smoke run; the real >=100-trial campaign is a manual, separate invocation, never run inside the automated test suite).
- Release-gate tests (`tests/test_homing_validation_release_gates.py`): no permanent loss after a recoverable camera dropout, no normal homing once the setpoint stream's own observation age exceeds its expiry, no non-finite commands under any injected fault, a sim-clock pause/reset does not abort the track, and every trial (including a forced recording-closer failure) ends with exactly one defined `RunOutcome`. All pass.

## 4.11.0 - Startup gate, outcomes, shutdown and replay geometry (plan Phase 8)
- New `rotorpy/guidance/startup.py`: pure `StartupGate` (`WAIT_ESTIMATE -> ENGAGE -> MOTOR_START|CLIMB -> STABILIZE -> HOMING`, `FAILED`). Homing begins only with a fresh estimate, valid attitude, confirmed armed+offboard and a settled hover (height/horizontal/vertical speed); bounded service waits (`bounded_service_wait`), arm attempts (offboard prelude stream first), motor start, climb, stabilisation and total time -- each timeout is a `STARTUP_FAILURE`. Offboard loss while homing is an `OFFBOARD_FAILURE` after a grace period. Bounds are named `PROPOSED_*` in `homing_config.py` (`startup_thresholds()`).
- Explicit startup stream policy (T3 carry-over): no estimate -> nothing sent; from a fresh estimate the tracker restamps a `StartupCommand` (velocity hold + own heading) every step, independent of the first image; the homing command is sent only after the gate opens, handed over at its own age. Before homing a lost link is not latched (the gate waits within its bounds); after homing opens, lost heartbeat/telemetry stays a fatal latch (proposed default, now ending the run with `OFFBOARD_FAILURE`/`ESTIMATOR_FAILURE`).
- Startup mode is an explicit flag (`--startup-mode`, launcher `HOMING_STARTUP_MODE`): `takeoff` (preferred documented path: ground spawn, arm, climb; estimator origin moved to the ground spawn via `alignment_from_config(config, "takeoff")`; offline state machine only) vs `airborne_spawn` (legacy simulation mode with gravity disabled until the rotors spin; remains the proposed default only because it is what has flown). Takeoff needs a live validation flight (Phase 9 protocol) before the default is flipped.
- New `rotorpy/guidance/run_failure.py`: `RecoverableError`/`ServiceUnavailable` (bounded `RecoverableBudget`) vs `FatalError` kinds (`StartupFailure`, `OffboardFailure`, `EstimatorFailure`, `SimulatorFailure`); unexpected exceptions are fatal (`SIMULATOR_FAILURE`, reason `unexpected:...`). The tracker's catch-and-continue is gone: `handle_step_error` keeps going only for recoverable errors within budget, otherwise latches the stream and queues the outcome.
- New `rotorpy/guidance/run_lifecycle.py` + `TelemetryLog.finish` single-outcome guard (`outcome_ignored` event on a duplicate) + `RunRecorder.close(flush_frames)`: exactly one outcome per run including failed startup and shutdown-before-outcome (`SIMULATOR_FAILURE`), announced on stdout (`RUN_OUTCOME {json}`) even with no/failing telemetry; every closer runs and failures are isolated (failing-sink tests). `main()` writes the page and shuts down on every exit path and returns a nonzero exit code for infrastructure outcomes.
- New truth-side `rotorpy/guidance/scoring.py` (`TruthScorer`, `score_traces`): target/vehicle truth interpolated to common sim times, exact segment-vs-finite-cylinder closest approach (high-speed pass between samples is contact), collision-event hook (`on_collision`; no live contact topic wired), target contact separate from ground contact, miss to the cylinder surface through `classify_run`. Termination no longer depends on the recorder or camera. Import-boundary test (`tests/test_homing_truth_boundary.py`) proves the guidance/estimator modules never reach the scorer and that Gazebo truth is read only after guidance has its command.
- `homing_page`/`gazebo_record`: `HomingRecord.geometry` (`ReplayGeometry`) draws the actual target cylinder (following a sampled moving target) and lists camera mounts/pitch/FOV from the config; telemetry ticks now carry the startup phase as `state`, the really transmitted setpoint and `failure_reason`.
- Not validated live: no Gazebo/PX4 here; startup times, takeoff mode and the `miss`-to-surface reach radius are proposed defaults.
- Fix round 1: bounded fallback for a failing `main()` construction (`RUN_OUTCOME`/outcome JSON, no bare traceback); `TruthScorer` now records `ground_miss_m` and a bounded `PROPOSED_REACH_WINDOW_S` reach criterion (a fly-over then a distant crash is no longer `TARGET_REACHED`) plus `target_truth_unavailable`, with a tightened `PROPOSED_MAX_TARGET_GAP_S` (0.25 s); guidance is no longer fed (and `ABORT` is discarded) while the startup gate is closed; `shutdown()` salvages a pending-but-undrained outcome instead of a wrong `SIMULATOR_FAILURE` and its done-flag is lock-guarded; `have_estimate` also checks per-field telemetry ages and `armed`/`offboard` are fed separately; the truth-boundary test derives `GUIDANCE_SIDE` from the directory (fixing relative-import detection too); scene consistency now checks the takeoff-mode ground spawn line.

## 4.10.0 - Maximum-feasible-speed guidance and PX4 integration (plan Phase 7)
- New `rotorpy/guidance/command_limits.py`: pure `VehicleEnvelope`/`limit_command`,
  the single place a Gazebo (mounts) path command's velocity/acceleration/yaw is
  bounded -- total speed (norm, not per-component), vertical rate, raw acceleration
  magnitude, per-tick acceleration (continuity) and jerk steps, yaw rate, and a
  visibility margin that scales both the speed and yaw-rate caps down as the tracked
  target nears the image edge. Non-finite input falls back to the previous (or
  zero/identity) command rather than propagating NaN/inf. Every bound actually
  applied appends a named reason. Property-style tests (`tests/test_command_limits.py`)
  cover randomized requests plus explicit NaN/inf cases.
- `rotorpy/guidance/speed.py` gained `max_feasible_velocity`: a total-speed (norm)
  objective, replacing the legacy per-component `desired_velocity` cap on the Gazebo
  path only (the legacy no-mounts path keeps `desired_velocity` unchanged -- every
  existing test still asserts its exact per-component output).
- `rotorpy/guidance/navigation.py` gained `pn_lead_point`: proportional navigation
  folded into the aim point itself (not only a separate acceleration field a mavlink
  mask may ignore), so changing `nav_constant` demonstrably changes the transmitted
  velocity whenever `target_estimator`'s `OBSERVABLE` relative velocity is nonzero.
  `HomingGuidance._steer` uses this only when `target_motion.status is OBSERVABLE`;
  otherwise it falls back to the pre-Phase-7 bearing-only aim point and records
  `"target_motion_unavailable:<reason>"` in the new `HomingCommand.limiting_reasons`.
- `HomingGuidance.update(t, ..., control_t=None)`: `t` is now the image's own
  *capture* time (every detection/dt/estimator-update computation lines up with the
  vehicle state already sampled at that instant); `control_t` (defaults to `t`,
  every pre-Phase-7 caller unaffected) is the separate, later processing instant,
  and only `TargetMotionEstimator.predict_to` advances to it. Fixes the carry-over
  gap where the tracker fed the processing instant into both roles.
  `Dockerfiles/camera_homing_tracker.py` now passes the capture time as `t` and
  `rospy.get_time()` as `control_t`.
- `HomingCommand.requested_velocity_ned`/`limiting_reasons` (Gazebo path only, `None`
  on the legacy path) expose the pre-limit request alongside the limited one;
  `telemetry.setpoint_fields_from_command` reports `requested_setpoint`/
  `limited_setpoint`/`limiting_reasons`, now populated by the tracker's `_record_step`
  alongside the existing `transmitted_setpoint`.
- `homing_config.vehicle_envelope()`: named `PROPOSED_VEHICLE_MAX_SPEED_M_S`/
  `_ACCEL_M_S2`/`_JERK_M_S3`/`_YAW_RATE_RAD_S`/`_VERTICAL_SPEED_M_S`,
  `PROPOSED_VISIBILITY_MARGIN_FRAC`/`_MIN_SPEED_SCALE`, all explicitly documented as
  proposed/unverified placeholders (no PX4 parameter dump or flight was performed).
  `PROPOSED_PN_LEAD_TIME_S` (PN-lead design constant) and
  `PROPOSED_ENABLE_ACCELERATION_FEEDFORWARD` (`False`) round this out.
- `HomingGuidance.enable_acceleration_feedforward` (default `False`, off): a
  documented, tested semantics flag the tracker's `_send` mavlink type-mask reads
  (`Dockerfiles/camera_homing_tracker.py`'s new `_position_target_type_mask`) --
  acceleration fields stay masked (ignored) by default, unchanged from every prior
  flight; flipping the flag is not itself "the fix" and still requires the live PX4
  feedforward-semantics validation this offline environment cannot perform.
- New `Dockerfiles/px4_characterization.py`: a documented, importable (not run here)
  PX4 parameter-dump (`dump_px4_parameters`) and velocity-step command-response
  recorder (`run_velocity_step_characterization`), plus the pure analysis
  (`analyze_step_response`/`analyze_velocity_tracking`) unit-tested on synthetic data
  (`tests/test_px4_characterization.py`) so a future live-flight log only has to
  supply the recording -- no measured limit anywhere in this entry is a real flight
  result.
- New tests: `tests/test_command_limits.py` (17), `tests/test_homing_vehicle_envelope.py`
  (9), `tests/test_homing_config_vehicle_envelope.py` (3), `tests/test_px4_characterization.py`
  (8), plus additions to `tests/test_homing_speed.py`, `tests/test_homing_navigation.py`,
  and `tests/test_gazebo_homing_startup.py` (mask toggling).
- Fix round 1 (review findings): `command_limits.limit_command`'s visibility-margin
  speed/yaw-rate reduction is now a soft cap approached through the continuity/accel
  step bound (never an instantaneous clamp like the absolute vehicle-envelope hard
  caps), fixing an up-to-~40x one-tick velocity jump when the tracked pixel jitters
  toward the image edge; `HomingGuidance._steer`'s mounts-path `acceleration_ned` is
  now the finite-difference slew of the transmitted velocity request (coherent with
  `velocity_ned`) instead of an independently-derived PN sightline-rotation-rate
  quantity that could disagree in sign/magnitude. See `task-7-report.md`'s "Fix round
  1" section for RED/GREEN evidence.

## 4.9.0 - Target-motion estimation (plan Phase 6)
- New `rotorpy/guidance/target_estimator.py`: a pure, unit-tested `TargetMotionEstimator`
  -- a timestamped constant-velocity Kalman filter over a ground target's own
  north/east velocity, with explicit covariance and Mahalanobis outlier rejection.
  State is `[relative_n, relative_e, target_vn, target_ve]`; the known vehicle
  velocity at each tick enters the predict step as an exact control input (not
  noise), so a stationary target's relative-position drift from the drone's own
  turning/accelerating is fully attributed to the drone and leaves the estimated
  target velocity at zero (`tests/test_target_estimator.py::test_stationary_target_does_not_acquire_false_motion_during_a_drone_turn`).
  The down component of the relative position is never filtered -- it is already
  deterministic from the vehicle's own height each tick (Task-2 ground-plane/
  target-reference geometry) -- so only the horizontal state is a Kalman estimate.
- Pixel uncertainty (`pixels.TargetObservation.uncertainty_px`) becomes a ground-
  plane measurement covariance via a numeric ray-perturbation Jacobian (perturb the
  camera ray by the pixel-derived angular sigma along two tangent axes, recompute
  `sightline.reference_relative_position`): this naturally inflates uncertainty near
  the horizon (small angle -> large ground displacement) and flags a ray whose
  perturbation leaves the plane entirely as ill-conditioned/`UNOBSERVABLE`, rather
  than reporting an exact position. `clipped`/low-`confidence` detections further
  inflate that covariance. A Mahalanobis gate (chi-squared, 2 dof) rejects an
  inconsistent jump instead of absorbing it into the filter. All numeric inputs
  (time, vehicle velocity, ray, pixel uncertainty) are checked finite and rejected
  explicitly rather than silently propagating NaNs (tracking.py's known gap, not
  repeated here).
- `predict_to(t_control, vehicle_velocity_ned, sightline_unit)` advances the stored
  filter (without mutating it) to a later control time -- processing-delay
  compensation -- and reports `relative_velocity_ned`/`closing_speed_m_s` (same
  sign convention as `navigation.pn_acceleration`'s stationary-target closing speed,
  generalized to a moving target). `TargetMotionEstimate.status` is `OBSERVABLE`
  only when fresh, well-conditioned, and within the configured bounded-motion
  envelope; otherwise `UNCERTAIN`/`UNOBSERVABLE` with a `reason` string -- callers
  must never treat a non-`OBSERVABLE` estimate as exact.
- `homing_config.py` gained the proposed, unverified ground-target-motion envelope
  and filter thresholds (`PROPOSED_MAX_TARGET_SPEED_M_S`/`PROPOSED_MAX_TARGET_ACCEL_M_S2`/
  `PROPOSED_TARGET_OUTLIER_CHI2_THRESHOLD`/`PROPOSED_MAX_TARGET_AGE_S`/
  `PROPOSED_MAX_TARGET_POSITION_SIGMA_M`/`PROPOSED_TARGET_CLIPPED_INFLATION`/
  `PROPOSED_TARGET_LOW_CONFIDENCE_INFLATION`/`PROPOSED_TARGET_CONFIDENCE_FLOOR`) and
  `target_motion_thresholds()`, unpacked straight into both
  `TargetMotionEstimator(...)` and `HomingGuidance(...)` (same parameter names, same
  convention as the Task-5 tracking thresholds).
- `HomingGuidance` wiring is Gazebo (mounts) path only (no NED ray geometry exists on
  the legacy no-mounts path): one `TargetMotionEstimator` is fed the chosen camera's
  tracked ray only on a genuine reference-plane hit (never the bearing-only fallback,
  "estimate range only where the observation geometry supports it"), and every tick's
  `HomingCommand.target_motion` carries the estimate `predict_to`'d to that tick's
  control time. Purely additive: no existing field (`velocity_ned`/`acceleration_ned`/
  `yaw_rad`/...) reads the estimate, so steering output is unchanged regardless of
  estimate status (Task 7 owns actually consuming it in the speed/PN law, with its own
  documented fallback to the existing bearing-only/pure-pursuit behavior whenever
  `target_motion.status` is not `OBSERVABLE`). `reset_derivative_history()` (clock
  discontinuity) also resets the estimator, alongside the existing PN history and
  per-camera associator tracks.
- `telemetry.py` gained `target_motion_fields_from_command`, populating the
  previously-unpopulated `TickRecord.target_motion` from `command.target_motion`
  (mirrors Task-4's `detection_fields_from_command`); wired into
  `camera_homing_tracker.py`'s `_record_step`.

## 4.8.0 - Recoverable tracking state machine (plan Phase 5)
- New `rotorpy/guidance/tracking.py`: a pure, camera-agnostic `TrackingStateMachine`
  (`STARTUP -> ACQUIRE -> TRACK -> TEMPORARY_LOSS -> REACQUIRE`, terminal
  `ABORT`/`COMPLETE`). Replaces `HomingGuidance`'s old one-way
  `_upward_latched`/`_lost`/`_permanent_loss` bookkeeping, shared by the legacy
  no-mounts path and the Gazebo mounts path alike: once the upward camera latched, any
  later loss disabled guidance for the rest of the flight even with the forward camera
  still seeing the target (the plan's documented baseline-failure evidence, now proven
  recoverable by `tests/test_homing_recorded_handoff_replay.py`, which replays the
  actual recorded frames from `Results/camera_homing_gazebo.html`).
- Camera selection: priority (upward over forward, the existing documented design)
  first, confidence second, with a switching-hysteresis margin that only protects an
  already-active, still-visible camera from a marginal rival (losing the active
  camera's own visibility always falls back immediately, no margin).
- Bounded recovery: `TEMPORARY_LOSS` tolerates a gap bounded by age
  (`PROPOSED_MAX_PREDICTION_GAP_S`) and, on the Gazebo path, by the per-camera
  associator's own growing track uncertainty (`PROPOSED_MAX_TRACK_UNCERTAINTY_PX`);
  whichever bound is tighter triggers the explicit, one-way `ABORT` failure response
  first. No permanent loss accumulates before the target is ever acquired or while
  acquisition/reacquisition is unconfirmed (`PROPOSED_ACQUIRE_FRAMES`/
  `PROPOSED_REACQUIRE_FRAMES`, default 1 frame: unchanged single-sighting lock/steer
  behavior).
- `HomingCommand.tracking_state`/`abort_reason` expose the state (also in telemetry's
  `decision_from_command`). Decision: `ABORT` maps to the T3
  `SetpointStream.mark_fatal()` failure-response path and the T1
  `RunOutcome.TARGET_LOST` outcome, wired into `camera_homing_tracker.py`'s `step()` --
  never a silently-held stale command after a prolonged loss.
  `HomingGuidance.complete(reason)` is the separate, external "flight is over"
  transition for the truth-side scorer/runner (Task 8 owns scoring); guidance itself
  never reads truth to decide either transition.
- Every camera switch, reacquire, or `reset_derivative_history()` (clock discontinuity)
  resets the proportional-navigation derivative history, generalizing a check that
  previously only covered the upward camera's first-ever steer.
- New proposed, unverified config defaults in `homing_config.py`
  (`tracking_thresholds()`): `PROPOSED_ACQUIRE_FRAMES`, `PROPOSED_REACQUIRE_FRAMES`,
  `PROPOSED_CAMERA_SWITCH_MARGIN`, `PROPOSED_MAX_PREDICTION_GAP_S`,
  `PROPOSED_MAX_TRACK_UNCERTAINTY_PX`.

## 4.7.0 - Detection acceptance, held-out evaluation, and guidance wiring (plan Phase 4)
- Acceptance test (`test_homing_pixels.py::test_opening_failure_frame_selects_the_cylinder_not_an_image_wide_region`) decodes the actual opening forward-camera frame from `Results/camera_homing_gazebo.html` (the plan's documented baseline-failure evidence) and proves the legacy `target_square` spans nearly the whole frame while `detect_target` picks the small cylinder; no detector code changed for this (the Phase-4 detector already did this correctly).
- `pixels.py` gained a held-out evaluation harness: `LabeledFrame`, `DetectionRates`, `split_tuning_and_held_out` (disjoint, reproducible via an injected `rng`) and `evaluate_detection_rates` (false-positive/missed-detection rates of bare per-frame `detect_target` calls, with a labeled ground-truth match radius so a wrong-target detection still counts as a miss). `test_homing_detection_eval.py` reports rates over a synthetic labeled set (lighting, texture, shadows, distractors, tiny distant targets) -- synthetic-set numbers only, not a real-world claim.
- `TargetAssociator.update` gained an additive `allow_reacquire` flag (default `False`, every existing caller unchanged): on a gated miss with an existing track, it retries one ungated search so a target that moved further than the gate currently allows is not permanently lost, while a same-frame distractor still loses to the gated (near) candidate, which is always tried first.
- `homing.py`'s `HomingGuidance` now consumes `pixels.detect_target`/`TargetAssociator` (one per camera, `allow_reacquire=True`) on the Gazebo (mounts) path instead of `target_square`/`target_pixel_count`; `HomingCommand` gained `detections` (per-camera `TargetObservation` for the tick, `None` on the legacy no-mounts path, which is untouched and keeps the old functions/behavior). `reset_derivative_history()` (called on a `VehicleState` clock discontinuity) now also drops any standing per-camera track. `test_homing_detection_wiring.py` proves a same-frame red distractor can no longer drag the locked reference across the image (the old bug, since `target_square` bounded every red-like pixel), and that NO_FRAME/NO_DETECTION/AMBIGUOUS stay distinct on `command.detections` instead of collapsing into one "didn't see it" signal.
- `telemetry.py` gained `detection_fields_from_command` (pure, unit-tested) populating the previously-unpopulated `TickRecord.candidates`/`selected`/`confidence` from `command.detections`; the tracker's `_record_step` now passes it through to `telemetry.step(...)`.
## 4.6.0 - Timestamp-aware tracker and independent setpoint streaming (plan Phase 3)
- New pure, unit-tested `rotorpy/guidance/` modules, moved out of `Dockerfiles/camera_homing_tracker.py`: `observation_buffer.py` (per-camera depth-1 latest-observation slots, independent freshness so one camera's new frame never refreshes the other's cached one; `decode_image` for rgb8/bgr8/rgba8/bgra8/mono8 with row-stride handling, explicit error on unsupported encodings); `vehicle_state.py` (`ClockModel` distinguishing sim time from wall time and flagging pause/reset/backward-jump; `AttitudeHistory` ring buffer with slerp interpolation and an in-range flag; `VehicleState` aggregating PX4-style `ATTITUDE_QUATERNION`/`LOCAL_POSITION_NED` samples with wall-clock ages); `setpoint_stream.py` (`SetpointStream`: independent periodic publisher, callable-based with an injectable clock, expiry and a documented failure response, stats for publish interval and observation age); `recording_worker.py` (bounded queue + background thread so a slow sink cannot block the control path, drop-oldest-on-full with a counter); `watchdog.py` (wall-time staleness watchdogs for heartbeat/telemetry/image comms links).
- `origin_alignment.EstimatorOriginAlignment` gained `attitude_to_world`/`attitude_to_estimator` (quaternion crosses the yaw-offset boundary the same way positions and vectors already did) and `height_above_ground_world` (height from a position already in the world frame).
- The tracker now reads vehicle attitude/position/velocity from PX4 telemetry via `VehicleState` (using `EstimatorOriginAlignment` wherever estimator-frame data crosses into world-frame guidance/telemetry), not Gazebo's model-state truth; Gazebo truth is read only for recording and outcome scoring (`_pose_truth`), gated so the service is not even called when neither telemetry nor the recorder is active. Setpoint publishing runs on its own `rospy.Timer` cadence, independent of the camera-processing loop; a stale or absent guidance command stops the normal command regardless of heartbeat/armed/offboard state. Recording (telemetry ticks, outcome) is submitted to a `RecordingWorker` off the control path.
- `homing_config.py` gained `PROPOSED_HEARTBEAT_TIMEOUT_S`/`PROPOSED_TELEMETRY_TIMEOUT_S`/`PROPOSED_IMAGE_TIMEOUT_S` and `watchdog_timeouts()`, alongside the per-module proposed defaults (`vehicle_state.PROPOSED_CLOCK_*`, `vehicle_state.PROPOSED_ATTITUDE_HISTORY_SAMPLES`, `setpoint_stream.PROPOSED_SETPOINT_EXPIRY_S`, `recording_worker.PROPOSED_RECORDING_QUEUE_DEPTH`).
- Tests: `test_observation_buffer.py`, `test_vehicle_state.py`, `test_setpoint_stream.py`, `test_recording_worker.py` (real background thread, `threading.Event`-synchronized, no sleeps), `test_watchdog.py`, `test_homing_config_watchdogs.py`; `test_homing_origin_alignment.py` extended for the new attitude/height methods. `test_gazebo_homing_startup.py` updated throughout for the new tracker internals (PX4-estimate-driven `step()`, `_poll_mavlink`, `_publish_setpoint`/`_send`, `_pose_truth`), preserving its existing coverage (gravity-link coverage, motor-ready thresholds, startup-hold timing, heartbeat persistence, telemetry/outcome recording, replay round-trip, vehicle-sourced startup heading).
- Fix round 1 (review findings): extracted the setpoint command/stamp decision into a pure `guidance/step_decision.py::command_and_stamp` and fixed `step()` restamping the setpoint stream's held command every tick even when holding stale data, so a dead camera/PX4 estimate now lets the stream actually expire; wired `any_stale`/`mark_fatal` (comms watchdog staleness and fatal `step()` failures now stop the normal command, sticky); `AttitudeHistory.record` tolerates duplicate/non-increasing sim timestamps (no more interpolation crash); `SetpointStream` gained a lock (`peek`/`stats_snapshot`, atomic command+time), and the tracker gained `_mav_lock`/`_flags_lock` for cross-thread pymavlink/flag safety; `SetpointStats` now counts only real publishes and is recorded in telemetry (`TickRecord.setpoint_stats`); `VehicleState`'s clock-discontinuity flag is sticky until `sample_at` consumes it, and `step()` resets a new `HomingGuidance.reset_derivative_history()` on one; a fresh frame from one camera no longer drops the other camera's still-recent cached frame (`observation_buffer.select_fresh_or_recent`); `setpoint_stream.PROPOSED_FAILURE_COMMAND` is now a named, documented default; `decode_image` no longer demands trailing stride padding on the last row; the image watchdog is touched only after a successful decode.
- Fix round 2: `VehicleState` is now lock-protected and `sample_at` is side-effect free; the clock discontinuity is consumed only by `take_discontinuity()` from `step()` (the 50 Hz publisher's `sample_at` can no longer swallow it). `CameraSlot` offer/take_fresh are locked. The image watchdog no longer latches `SetpointStream.mark_fatal` (camera dropouts self-heal via command expiry); only a *lost* (touched-then-silent, `CommsWatchdogs.lost`) heartbeat/telemetry link or a `step()` exception is fatal, with the first reason kept in `stats.fatal_reason` and the stale links in telemetry `setpoint_stats.stale_links`. Fatal-forever on a telemetry/heartbeat blip is a proposed default.

## 4.5.0 - Gazebo camera geometry and one authoritative scene (plan Phase 2)
- Fixed the off-axis sign error: the Gazebo path now converts pixels camera -> body FRD -> NED (`camera_geometry.CameraMount`, `pixel_ray_ned`, `project_ned_point`, `mount_from_gazebo_pose`), so image-right of a north-facing vehicle is east (the old path was mirrored, ~23 deg off at 224 px). Each camera's translation (forward: 0.36 m ahead, 0.05 m up) is in the ray origin; the sightline is from the body origin to the ray's hit on the target-reference plane (`sightline.reference_relative_position`).
- `HomingGuidance` takes `forward_mount`/`upward_mount` for that geometry. Without mounts it keeps the legacy RotorPy example convention (mirrored body +y, `_sightline_ned`) as an explicit compatibility boundary; `gazebo_bridge.attitude_homing_to_ned_frd` adapts the homing quaternion. `guidance_from_config` is the Gazebo (mounts) path.
- Target position no longer reaches guidance: `initial_velocity_from_config` is gone; before lock the guidance flies `initial_speed_m_s` along the vehicle's own heading at its first update (runner and tracker too; tracker startup yaw = measured heading).
- `scene.TargetReference`: ground contact vs visible centre (cylinder centre is height/2 above contact); config adds `gazebo_target_radius_m`/`gazebo_target_height_m`; guidance tracks the visible centre. `gazebo_scene_from_config` gives the replay page the cylinder's bounding box and the real camera mounts (`forward/upward_camera_position_flu_m`).
- `origin_alignment.EstimatorOriginAlignment` (+ config `estimator_origin_world_ned`, `estimator_yaw_offset_deg`, PROPOSED): world <-> estimator translation, heading offset and ground plane. Not yet wired into the tracker, which still reads Gazebo truth.
- `scene_consistency.py`: `validate_camera_info` (ROS CameraInfo-like dict vs config intrinsics), `check_scene_consistency` (config vs sdf cameras, target cylinder, launch spawns); module docstring holds the live rendered-image validation protocol (not run: no Gazebo).
- Tests: `test_homing_lateral_sign.py` (ENU/FLU oracle, original-code RED), `test_homing_gazebo_camera_model.py` (projection/reconstruction, PinholeCamera rendering in ENU/FLU), `test_homing_scene_consistency.py`, `test_homing_origin_alignment.py`.
- Fix round 1: once locked, the Gazebo (mounts) path froze velocity/acceleration forever as soon as height dropped to/below the 1.5 m visible-centre reference height (`reference_relative_position` returns None there, not only when the ray points above the horizon). `HomingGuidance._sightline_and_relative` now falls back to steering from the camera-ray bearing alone in that case, keeping `tracking=True`; the above-horizon case is unchanged (still a hold). `_MIN_COURSE_SPEED_M_S` is now also a `HomingGuidance(min_course_speed_m_s=...)` parameter, and `homing_config.PROPOSED_MIN_COURSE_SPEED_M_S` (1.0, unchanged value) feeds it from `guidance_from_config`.

## 4.4.0 - Homing diagnostics, run outcomes and replay (plan Phase 1)
- `guidance/telemetry.py`: per-run JSONL (`Results/gazebo_runs/<unique run id>/telemetry.jsonl`, never overwritten) with a metadata record (config, firmware id, PX4 params, rendering mode, timing), per-tick `TickRecord`, events (acquisition/handoff/loss) and a final outcome. `FrameStore` saves lossless uint8 `.npy` frames (around events, or all with `HOMING_SAVE_ALL_FRAMES=1`). Every write is failure-tolerant and a repeatedly failing log disables itself.
- `outcome.py`: `RunOutcome` (TARGET_REACHED, GROUND_MISS, TIMEOUT, TARGET_LOST, ESTIMATOR/OFFBOARD/SIMULATOR/STARTUP_FAILURE) and `classify_run`; ground contact alone is never TARGET_REACHED. `PROPOSED_REACH_RADIUS_M` (1.5 m) in `homing_config.py` is an unverified proposal.
- `guidance/replay.py`: `replay_run` reruns guidance on recorded inputs and frames without Gazebo and compares decisions; it stops at the first tick with missing frames. `guidance_from_config` is now shared by the tracker and replay.
- `Dockerfiles/camera_homing_tracker.py` records each step and the scored outcome through thin, exception-guarded calls. Not flown: PX4 params and firmware id come from the environment (`PX4_FIRMWARE_ID`), not queried live.

## 4.3.0 - Robust target detection (plan Phase 4)
- `guidance/pixels.py`: `detect_target` finds the red target as a connected component (red dominance and saturation, area/fill/aspect checks, border clipping flagged with inflated uncertainty) and returns a frozen `TargetObservation` with `DetectionStatus` NO_FRAME/NO_DETECTION/AMBIGUOUS/DETECTED.
- `TrackPrediction` gates candidates; `TargetAssociator` keeps a per-camera track so distractors cannot move the reference. Not yet wired into `homing.py`; the legacy `target_*` functions are unchanged.

## 4.2.1 - Camera homing documentation
- Correct the current Python controller selection and distinguish it from Gazebo's PX4 control.
- Document Gazebo's GPU and software rendering, startup, automatic stop, and recording behavior.

## 4.2.0 - Stop Gazebo after homing
- Save the flight page and stop the Gazebo session when homing reaches the ground or its configured timeout.
- Supervise and clean up only the processes started by the simulation launcher.

## 4.1.0 - NVIDIA Gazebo rendering
- Use the NVIDIA GPU for Gazebo cameras and visualization by default, verifying the OpenGL renderer in the container.
- `LIBGL_ALWAYS_SOFTWARE=1` explicitly selects software rendering; headless camera rendering retains the X display.

## 4.0.0 - Root Gazebo homing launcher
- Moved `run_camera_homing_sitl.sh` to the project root; the old `Dockerfiles/` path no longer works.

## 3.14.2 - Gazebo motor startup before homing
- Disable throw launch, wait for the motors to spool, and stabilize at the starting altitude before commanding camera homing.
- Start the Gazebo flight recording after the startup hover so initialization does not consume the flight timeout.

## 3.14.1 - Stable Gazebo homing startup
- Pause physics while spawning and disable gravity on every Hummingbird link, including the GPS, until PX4 arms in offboard mode.
- Retain the last PX4 heartbeat state between updates instead of repeatedly requesting arm and offboard.

## 3.14.0 - Larger Gazebo homing target
- Tripled the Gazebo target cylinder's dimensions to 1.5 m diameter and 3 m height, keeping it on the ground.

## 3.13.2 - Local Conda environment
- Created the Python 3.11 `rotorpy` environment with an editable installation of all project extras and CPU-only PyTorch.
- Selected it in VS Code, configured the Conda executable, and documented shell activation without relying on Conda being on PATH.

## 3.13.1 - Forward camera clear of the airframe
- The Gazebo forward camera sits 0.36 m ahead of the body and 0.05 m up, still pitched 10° down. The shell, legs, and rotors are behind that lens.
- Propeller visuals are scaled to the 0.1 m rotor disk. The mesh was a metre across, which is the red and blue shape in the forward picture.

## 3.13.0 - Gazebo homing page
- The Gazebo tracker writes `Results/camera_homing_gazebo.html` when the flight hits the ground, times out, or the tracker stops. The page is the same slider view as `Results/camera_homing.html`.
- The SITL container installs Pillow when it is missing, because that page encodes the camera pictures with it.

## 3.12.6 - Restart Gazebo if spawn aborts it
- The Hummingbird spawn waits until Gazebo is serving, then checks that `gzserver` is still alive. An empty transport header aborts the server during spawn; the launch starts Gazebo again instead of booting PX4 against a dead server.

## 3.12.5 - Kill the sim container first
- `run_hummingbird_sitl.sh` removes `rotorpy-hummingbird-sitl` before checks, xhost, or starting Gazebo.

## 3.12.4 - Software GL for the Gazebo window
- The homing launch uses software OpenGL. Nouveau aborts `gzclient` after the window opens, with an empty Gazebo header. `LIBGL_ALWAYS_SOFTWARE=0` keeps the GPU.

## 3.12.3 - Gazebo server survives startup on this host
- The SITL container is not started with a docker TTY. That TTY makes `gzserver` abort with an empty transport header.
- If `gzserver` still aborts, the next attempt clears it and uses software GL. Nouveau DRI was aborting the server the same way.

## 3.12.2 - Retry PX4 arm for camera homing
- Offboard is requested as PX4 main mode 6. The packed heartbeat value was cast away, so the vehicle stayed in loiter.
- The tracker asks again until the heartbeat is armed in offboard. Gravity stays off until then, so the 30 m spawn does not fall during the wait.
- The offboard setpoint is velocity and yaw. The homing acceleration is the RotorPy feedforward, and PX4 was tilting the Hummingbird with it.
- The airframe enables in-air start and sets hover thrust for the 0.68 kg vehicle. PX4 otherwise treats the 30 m spawn as landed and commands zero thrust.

## 3.12.1 - Gazebo path variables on a fresh container
- `sitl_hummingbird_run.sh` sets `GAZEBO_PLUGIN_PATH`, `GAZEBO_MODEL_PATH`, and `LD_LIBRARY_PATH` before sourcing PX4's setup script. Nounset was aborting the launch when those were unset.

## 3.12.0 - Gazebo camera homing
- The Hummingbird Gazebo model has the forward and upward cameras from `examples/camera_homing.jsonc`.
- `Dockerfiles/run_camera_homing_sitl.sh` spawns a red 0.5 m by 1 m cylinder on the homing ground point and runs `camera_homing_tracker.py`, which homes from those pictures through PX4 offboard.

## 3.11.0 - Hummingbird Gazebo Classic injection
- `gazeboModels/hummingbird/` is the AscTec Hummingbird mesh and a PX4 Gazebo Classic SDF (mass 0.68 kg, plus layout, arm 0.17 m).
- `Dockerfiles/run_hummingbird_sitl.sh` bind-mounts that model into the existing image `px4-noetic-sim-ros`. `sitl_hummingbird_run.sh` spawns it. `px4_noetic_sim_bash.sh` opens a shell with the same mounts.

## 3.10.0 - Camera homing JSONC
- `examples/camera_homing.jsonc` holds the homing scene, positions, and controller. `controller` is `geometric` (SE3Control) or `pid` (Px4Cascade). The shipped choice is `pid`.
- `examples/camera_homing.py` reads that file for the flight and the sweep.

## 3.9.0 - One folder per controller
- `SE3Control`, `Px4Cascade`, `RaptorFoundationPolicy`, and the control template each live in their own package under `rotorpy/controllers/`.
- Class imports stay `rotorpy.controllers.quadrotor_control`, `rotorpy.controllers.px4_cascade`, and `rotorpy.controllers.raptor`. PX4 gains and math import from `rotorpy.controllers.px4_cascade`.

## 3.8.0 - PX4 cascade on homing
- `Px4Cascade` runs the PX4 position, velocity, attitude, and rate loops and outputs Hummingbird motor speeds.
- The homing runner commands the velocity tier in PX4 NED. Firmware gains are unchanged.

## 3.7.1 - Upright homing acceleration
- The flat output accelerates along the homing velocity miss over half a second, scaled so the specific force stays inside a 45° upright cone. The opening motion is a pitch on the short arc.

## 3.7.0 - Upward camera for the homing close
- A second camera, aimed 70° above the nose, steers once it sees the target. Homing aims through the center of the square around that target.
- The flight stops at the ground or at 20 seconds. The homing page shows both pictures, that square, and both frustums.

## 3.6.1 - One body frame on the homing page
- The camera drawing is the frustum only. The body FRD axes are the only coordinate frame, beside the drone sketch.

## 3.6.0 - FRD drone and camera frustum
- The homing-page body axes and the X airframe are forward-right-down. Prop circles stay on the upper side, opposite the down axis.
- The camera frustum and camera triad are drawn again, in the simulator camera frame.

## 3.5.3 - Homing scene without the frustum
- The Plotly scene no longer draws the camera frustum or the camera triad. The body axes and the drone remain.

## 3.5.2 - Larger drone glyph
- The homing-page drone is twice the 3.5.1 size. Prop circles stay just above the arm tips.

## 3.5.1 - Smaller drone glyph
- The homing-page drone is one tenth the previous size. Prop circles stay just above the arm tips.

## 3.5.0 - Drone glyph on the homing page
- The Plotly scene draws the Hummingbird as an X. Forward arms and their prop circles are green, rear arms and their prop circles are red.
- Each prop circle sits a short distance above its arm tip, on the body-up side.

## 3.4.0 - Camera homing Plotly page
- `examples/camera_homing.py` writes `Results/camera_homing.html` instead of opening the matplotlib animation.
- The page shows the 3D path, target box, body axes, and camera frustum beside that instant's camera image. The slider selects the capture time.

## 3.3.0 - FRD-NED world frame
- The world switch is `World.frame`: a world chooses FLU-ENU or FRD-NED, and an unset frame stays FLU-ENU. Gravity, thrust, the IMU, wind filters, and the PX4 and ArduPilot bridges follow that choice.
- `rotorpy/frames.py` converts vectors, attitudes, yaw, bounds, and flat outputs between FLU-ENU and FRD-NED, and `apply_frame` calls `set_frame` on objects that define it.
- Example equivalence: the listed examples finish on the same physical state in FRD-NED as in FLU-ENU after those maps.

## 3.2.0 - Camera homing animation
- `examples/camera_homing.py` plays the nominal flight as a third-person 3D view beside the drone camera, using the same animation layout as `camera_demo.py`.
- The sweep still prints one line per navigation constant.

## 3.1.0 - Camera homing example
- `examples/camera_homing.py` prints one nominal camera-homing miss or timeout.
- `--sweep` repeats the flight for navigation constants 2, 3, 4, and 5.

## 3.0.2 - Writable acceleration array in wind filter example
- `examples/wind_filter_example.py` copies the acceleration array before subtracting thrust. Pandas 3 `to_numpy()` is read-only.

## 3.0.1 - NumPy 2 waypoint stacking
- `examples/multimav_multiprocessing_demo.py` uses `np.vstack` for MinSnap waypoints. `np.row_stack` was removed in NumPy 2.
