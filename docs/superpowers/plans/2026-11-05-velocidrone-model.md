## Goal

Add one Velocidrone FPV quad as a first-class RotorPy model, ported from C# to Python, covering all three modules: physical, aerodynamical, and controller. It must plug into the existing model library (`rotorpy/vehicles/`, `rotorpy/controllers/`) and run in `Environment` like `hummingbird_params.py` + `SE3Control` do today.

## Success Criteria

- New `rotorpy/vehicles/velocidrone_params.py` (or `<model>_params.py`) loads one chosen Velocidrone quad from `recon/flight-model/drone-properties.csv` with mass, inertia, geometry, motor, prop, ESC, battery, and frame-aero numbers in SI units.
- New Python propulsion/aero code reproduces `recon/flight-model/PhysicsModel.reconstructed.cs` (`StepProp`, `MotorCalc`, `Discharge`, `StepDrag`, `ApplyProp`) within stated tolerances on golden fixtures derived from the C# sources — no Unity/Burst dependency.
- New controller package `rotorpy/controllers/velocidrone_betaflight/` reproduces the `BetaFlight420` rate loop (`GyroToBetaflight` low-pass with `gyro_time_constant`, PID, motor 1000–2000, ESC `esc-profile-*.dat` curve) behind the standard controller interface from `rotorpy/controllers/README.md` and `controller_template/`.
- New vehicle behavior integrates with `Multirotor.step()/statedot()/compute_body_wrench()` conventions from `rotorpy/vehicles/multirotor.py` and `rotorpy/vehicles/README.md`; either as pure params or as a documented `VelocidroneMultirotor(Multirotor)` subclass if per-prop state is needed.
- TDD: failing tests land first for each module, then implementation makes them pass; existing suite (`tests/test_controllers.py`, `tests/test_env.py`, `tests/test_examples.py`) stays green.

## Approach

Do not wrap C# or call Unity. Port the already-reconstructed equations in `Source/reconstructed/src/` and `recon/flight-model/PhysicsModel.reconstructed.cs` to NumPy Python, following existing RotorPy patterns (`hummingbird_params.py`, `crazyflie_params.py` for params; `quadrotor_control/` + `px4_cascade/` for controller packaging).

Key decisions:

- **Which quad:** assume one 5-inch reference build as the default — `AOS 5.5` (model 89, Gemfan 5040/5045, EMAX 2300Kv-class data in `drone-properties.csv`) — but write the params loader so any of the 125 rows can be selected. Rejected: porting all 125 at once; too large and untestable. Open question below confirms the pick.
- **Vehicle shape:** default to params-only reuse of `Multirotor` (thrust `k_eta/k_m`, drag `c_Dx/c_Dy/c_Dz`, rotor `k_d/k_z/k_h/k_flap`, motor `tau_m`) if validation passes; fall back to a thin `VelocidroneMultirotor` subclass only for state Velocidrone keeps per prop that `Multirotor` lacks: `PropWash`, `VrsInflow`, `VrsBlend`, `WashAlign`, `Omega` integration via `(m.Torque - propTorque)/moi`. Rationale: keeps `Environment`, IMU, and plotting support for free; isolates the only real architectural mismatch.
- **Controller scope:** port only the acro/rate Betaflight path used in flight (`GyroToBetaflight` low-pass with `dt*TimeConst`, PID, motor 1000–2000, ESC `esc-profile-*.dat` curve via `Esc.Input` → `PropUnit.Input`), not OSD/GPS/failsafe/modes in `BetaFlight420.decompiled.cs`. Rationale: matches what `Px4Cascade` did — inner loop only.
- **Units/frames:** convert at the boundary — inches/39.37 and mm/1000 to metres, decidegrees to rad, Unity Y-up body quirk (`body +Y` thrust in `StepProp`) to RotorPy FLU-ENU `thrust_axis = +z` with `set_frame()`/`M_FLU_TO_FRD` handling. Treat duplicate-literal methods in the decompiles as decoys per `Plans/VELOCIDRONE_REVERSE_ENGINEERING_PLAN.md` quarantine rule; only `PhysicsModel.reconstructed.cs` + matching `*.decompiled.cs` are truth.
- **Execution model:** contract-first, then parallel TDD builders, then integration, then independent reviewers. Reviewers do not share code with builders.

## Steps

Phase 0 — contracts and fixtures (one agent, blocks all builders):

- Freeze Python interfaces: params dict keys compatible with `Multirotor.__init__`; function signatures `step_prop(prop, motor, esc, pack, throttle, dt)`, `motor_calc(...)`, `step_drag(...)`, `betaflight_update(gyro_rad_s, attitude, rc, dt) -> cmd_motor_speeds`.
- Extract golden fixtures: 2–3 hover/forward-flight/motor-step cases with hand-computed or C#-pinned numbers from `StepProp`/`MotorCalc`/`Discharge`/`StepDrag`; capture `propcl.dat`/`pcl*.dat` Cl-table lookup (`LookupCl`, 900 samples, `value*0.2`) as a `.npy`/`.csv` fixture.
- Decide params-only vs subclass on paper by mapping every `PhysicsModel` state variable to a `Multirotor` slot; record gaps.

Phase 1 — parallel TDD builders (four agents, no shared files):

- A. Physical/params: `velocidrone_<model>_params.py` from `drone-properties.csv` row + `Frame.moi`/`vd_model_moi`, rotor positions, `tau_m`-equivalent from `MSRGain`/`FastRampTC`, `rotor_speed_min/max` from `min_throttle`/`throttle_cap`. Tests: unit conversion, mass/inertia sanity, hover-throttle solves weight.
- B. Propulsion chain: `rotorpy/vehicles/velocidrone_propulsion.py` — `PropPrecalc`, `LookupCl`, `StepProp` (thrust, `vi`, `washTarget`, inflow lag, VRS branch, `propTorque`, `Omega` update, `Enable3D` clamp), `MotorCalc` (emf, `msr`, braking, current clamp, torque), `Discharge` (4-calls-per-step voltage update). Tests: per-function golden values, NaN-gamma guard, negative-thrust withholding in `ApplyProp`.
- C. Frame aero: `step_drag` port (`NewDrag` effective-area + `dragCoef`/`expoDrag`/`frameLiftCoef`/`fcl.dat` lift + induced `0.05*thrustSum` cap, else quadratic + static-below-3 m/s). Tests: zero-speed, high-speed, and wind-added-velocity cases.
- D. Controller: `rotorpy/controllers/velocidrone_betaflight/` (`__init__.py`, `gains.py`, `controller.py`, `rates.py`) — gyro remap + `dt*TimeConst` low-pass, Betaflight PID + anti-gravity/iterm-relax as configured in the chosen row, rates table from `Rate_Defaults`, output `cmd_motor_speeds` via 1000–2000 + ESC curve. Tests: step response vs C# trace, saturation, angle-mode decidegree path.

Phase 2 — integration (one agent after A–D are green):

- Wire params + propulsion + aero into `Multirotor` or the subclass; add `set_frame()` handling, `get_cmd_motor_speeds` path, example `examples/basic_usage_velocidrone.py`; update `rotorpy/vehicles/README.md` and `rotorpy/controllers/README.md`.

Phase 3 — independent reviewers (two agents, read-only then report):

- R1 physics fidelity: every formula traced to `PhysicsModel.reconstructed.cs` / `VDroneCtrl.decompiled.cs` / `Assets.PropUnit.decompiled.cs` / `Drag*.decompiled.cs` / `Battery*.decompiled.cs`; flags unit/frame/sign errors and decoy-literal use.
- R2 API + tests: conformance to `Multirotor`/`controller_template` contracts, no `Environment`/`simulate.py` regressions, coverage of edge cases (motor limits, cutoff, VRS descent, ground effect), batched-env impact noted as non-goal.

## Validation Plan

- Per-module (TDD red first): `pytest tests/test_velocidrone_{params,propulsion,aero,controller}.py -q`; each must fail before implementation and pass after.
- Integration: hover + 5 m/s forward-flight script vs `basic_usage.py` baseline; `pytest tests/test_controllers.py tests/test_env.py tests/test_examples.py -q` stays green.
- Highest-risk check: per-prop `PropWash`/`VrsInflow` state vs stateless `Multirotor.compute_body_wrench` — if hover trim diverges >5% from C# fixture, the subclass path is mandatory.

## Risks / Open Questions

- **Which single model?** Assumed `AOS 5.5` (model 89). Tell me if you want `7 Wonders` (model 117) or another row instead.
- RotorPy lumped coefficients (`k_eta/k_m/k_d/k_z`) vs Velocidrone blade-element + momentum theory: exact match is impossible; tolerance-based golden tests are the contract.
- Scope: `Source/reconstructed/` has `Battery/`, `TEMotor/`, `TESController/`, `Wind/` C# tests — port only what flight needs; full battery emulation and `WindManager` are optional.
- Perf: per-rotor Cl-table + wash-filter per `step()` is heavier than `Multirotor`; keep tables vectorized, no per-step file I/O.
- Non-goals: all 125 models, batched (`torch`) port, Gazebo/PX4 bridge, OSD/telemetry modes.
