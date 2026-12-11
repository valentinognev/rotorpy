# Velocidrone Gazebo Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Import the Velocidrone origin project's Gazebo models, geometries, and actuator plugin into this repo so a Velocidrone drone (starting with AOS 5.5) flies in Gazebo with its real geometry and physics.

**Architecture:** Copy (never move) per-model artifacts from `/home/valento/ReverseEng/Velocidrone/` into `gazeboModels/<drone>/` via a checked-in sync script that records provenance; sync real motor positions from `nodes.json` into the Python params; vendor both actuator plugin sources verbatim and verify them through the origin's own Docker build gates (no new build system invented here).

**Tech Stack:** Gazebo Classic (SDF 1.6, existing SITL flow) + gz-sim sources vendored for later, C++ ModelPlugin/System, Python sync script, pytest.

**Spec:** `/home/valento/ReverseEng/Velocidrone/README.md` (mandatory, read first — current reconstruction status),
`/home/valento/ReverseEng/Velocidrone/UPDATES.md`, `/home/valento/ReverseEng/Velocidrone/Plans/gazebo-close-all-gaps-plan.md`,
plus these ground-truth paths (read before implementing):
- SDF generator + models: `/home/valento/ReverseEng/Velocidrone/Source/reconstructed/sim/models/<drone>/model.sdf`, `tools/sdfgen/sdfgen.py`
- Meshes: `/home/valento/ReverseEng/Velocidrone/recon/gazebo/<drone>/` (`collision/*.stl`, `visuals/*.dae`, `convert-manifest.json`)
- Geometry: `/home/valento/ReverseEng/Velocidrone/recon/meshes/<drone>/nodes.json` (motor `pos`), `manifest.json`, Blender world sidecars (`<slug>_world.json` TRS)
- Assembly review (known-defect list): `/home/valento/ReverseEng/Velocidrone/Plans/blender-assembly-review.md`
- Plugin: `/home/valento/ReverseEng/Velocidrone/Source/reconstructed/src/GazeboClassic/VelocidroneClassicPlugin.cc/.hh`, `src/GzSim/`, `physics-core/include/rotor_physics.hpp`, `physics-core/max_thrust.tsv`
- Build gates: `docker/build-classic.sh test`, `docker/build-gzsim.sh test`, `physics-core/run.sh`, `tests/hierarchy/test_fleet.py`
- Cl tables (verbatim recovery): `/home/valento/ReverseEng/Velocidrone/recon/tables/` (`pcl*.tsv` + provenance; first 900 entries live)
- Params: `/home/valento/ReverseEng/Velocidrone/Source/reconstructed/drones/aos_5_5.jsonc`
- Existing SITL wiring (pattern to follow): `gazeboModels/hummingbird/`, `Dockerfiles/run_hummingbird_sitl.sh`, `run_camera_homing_sitl.sh`

## Global Constraints

- Read-only origin: never write under `/home/valento/ReverseEng/Velocidrone/`; copy out, don't move.
- Per-model import only: the full `recon/gazebo/` fleet is 1.2 GB — never copy it whole (AOS 5.5 is ~4.3 MB).
- Docker-only for builds/sim runs; host runs pytest only.
- SDF stays 1.6 and Gazebo Classic (matches the existing hummingbird SITL flow; the origin SDF is `gz sdf -k` clean in Classic and Harmonic, and one SDF drives both modules).
- Python physics default unchanged: `vd_gravity` opt-in only, `d=0.17` fallback stays until Task 1 proves the new geometry.
- Known origin defects are fenced, not inherited: the SDF generator drops per-node scale/rotation and emits the renderer-less motor unit-cubes as 1 m links (README open gaps) — motor *joint poses* are still authoritative, motor *link geometry* is not; battery is prefab-inactive (hidden) in 112/113 drones; textures are deferred.
- 113 shippable prefabs, not 125: 12 retired DB models have no gazebo/mesh output — the sync script reports them as unsupported, never as empty models.
- Python/SDF mass convention mismatch is documented, not silently copied: the SDF inertial mass for AOS 5.5 is 0.176 kg while the Python model flies 0.626 kg — Task 2 records the deviation and its hover-thrust consequence.

## Review Focus

- Missing-file input: origin path absent, model retired (12 DB models have no gazebo output), or single missing mesh — sync script must fail naming the exact expected path, never import a partial model (pinned by Task 2 + 3 tests).
- Phantom geometry: renderer-less motor unit-cubes and prefab-inactive battery branches look like real links in the SDF — Task 1 cross-checks motor poses across three sources, Task 2 asserts the battery link stays hidden; a person inspecting the spawned model must not mistake 1 m placeholder cubes for airframe.
- Unit/scale mismatch: Unity meters vs SDF meters, or Python 0.626 kg vs SDF 0.176 kg mass, surfacing as a hover-thrust mismatch — Task 1 test asserts motor positions agree to 1e-6 across sources; Task 2 records the mass deviation with its hover consequence.
- Stale copy: origin re-dumps meshes or tables after import — sync script re-verifies `convert-manifest.json` SHA256 per file and provenance headers per table, failing on drift (Task 2 + 5 tests).
- Plugin/simulator drift: `libvelocidrone_classic.so` built against different Gazebo headers than the SITL image, or SDF edited so `gz sdf -k` no longer passes — Task 4 test checks the plugin entry symbol, records the image digest, and gates on the origin's own `gz sdf -k` + `build-classic.sh test` results.

---

## File Structure

- `scripts/sync_velocidrone_model.py` (new): copies one model from origin into `gazeboModels/<drone>/`, verifies SHA256 per `convert-manifest.json`.
- `gazeboModels/aos55/` (new): `model.sdf`, `model.config`, `meshes/*.stl|*.dae` — copied artifacts, never hand-edited (edits go through the sync script).
- `rotorpy/vehicles/velocidrone_params.py` (modify): AOS 5.5 `rotor_pos` from `nodes.json` motor positions.
- `tests/test_velocidrone_gazebo_sync.py` (new): all sync/geometry tests below.
- `Dockerfiles/velocidrone_plugin/` (new): vendored Classic + GzSim sources, `rotor_physics.hpp`, `SOURCES` (origin SHAs + image digest + gate results). No new CMakeLists/build script: compilation stays behind the origin's `docker/build-classic.sh` / `docker/build-gzsim.sh`; mounting the built `.so` into the SITL run is a later plan.
- Task 5 data: verbatim Cl tables + `PROVENANCE` (either under `rotorpy/vehicles/velocidrone_cl_tables/` or via the sync script `tables` mode — Task 5 implementer picks one, records the choice in the commit message).

## Task 1: Sync AOS 5.5 motor geometry into Python params

**Files:**
- Modify: `rotorpy/vehicles/velocidrone_params.py`
- Test: `tests/test_velocidrone_gazebo_sync.py`

**Interfaces:**
- Consumes: `recon/meshes/aos55/nodes.json` motor entries (`parts/motor-N.mesh.json` → `pos` [x, y, z] Unity meters).
- Produces: `velocidrone_quad_params()['rotor_pos']` in FLU meters for AOS 5.5, exported helper `velocidrone_rotor_positions(model_id)`.

Coordinate map (Unity → FLU, pinned by test): `FLU_x = Unity_z`, `FLU_y = -Unity_x`, `FLU_z = Unity_y`. AOS 5.5 Motor 1 Unity `pos = [-0.0845, 0.0149, 0.0675]` → FLU `r1 = [0.0675, 0.0845, 0.0149]`. Motor 2/3/4 analogously. Because `nodes.json` motor cubes are renderer-less placeholders (quarantined in `NoRenderer`, never drawn) and the SDF emitter has a known 1 m-cube bug, no single source is trusted alone: the test triangulates `nodes.json` pos → SDF `motor_N_mount` joint pose → Blender `<slug>_world.json` TRS sidecar where present. A source that disagrees beyond 1e-6 is a finding against that source, recorded in the test docstring — never papered over by averaging.

- [ ] **Step 1: Write the failing test**

```python
def test_aos55_rotor_pos_matches_nodes_json():
    params = velocidrone_quad_params(89)
    assert params["rotor_pos"]["r1"] == pytest.approx(np.array([0.0675, 0.0845, 0.0149]), abs=1e-6)
    # r2/r3/r4 asserted analogously from nodes.json motor-2..4 pos,
    # each cross-checked against sim/models/aos55/model.sdf motor_N_mount poses
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/valento/Anaconda3/envs/rotorpy/bin/python -m pytest tests/test_velocidrone_gazebo_sync.py::test_aos55_rotor_pos_matches_nodes_json -q`
Expected: FAIL (current `d=0.17` X-quad values differ).

- [ ] **Step 3: Implement `velocidrone_rotor_positions(89)` in `rotorpy/vehicles/velocidrone_params.py`, wire into `velocidrone_quad_params`, keep `d=0.17` fallback when origin path is absent**

- [ ] **Step 4: Run test to verify it passes**

Run: same as Step 2 plus full `tests/test_velocidrone_params.py -q`
Expected: PASS, all existing params tests still green.

- [ ] **Step 5: Commit**

```bash
git add rotorpy/vehicles/velocidrone_params.py tests/test_velocidrone_gazebo_sync.py
git commit -m "feat: sync AOS55 rotor geometry from origin nodes.json"
```

## Task 2: Import the AOS 5.5 Gazebo model (SDF + meshes)

**Files:**
- Create: `scripts/sync_velocidrone_model.py`, `gazeboModels/aos55/**`
- Test: `tests/test_velocidrone_gazebo_sync.py`

**Interfaces:**
- Consumes: `Source/reconstructed/sim/models/aos55/{model.sdf,model.config}`, `recon/gazebo/aos55/{collision,visuals}/`, `convert-manifest.json`.
- Produces: `gazeboModels/aos55/` tree; `sync_velocidrone_model.py aos55` is idempotent.

Copy set: `model.sdf`, `model.config` (SDF `model name` must stay `aos55`), every mesh referenced by the SDF (`meshes/*.stl`, `meshes/*.dae`). Rewrite nothing inside the SDF except mesh `uri` scheme if needed to `model://aos55/meshes/...` (record any rewrite in the sync log output). The SDF's 1 m motor-cube links and visible battery link are imported verbatim (provenance over prettification); the battery link stays present-but-hidden per the prefab-faithful default, asserted below. Retired DB models (12, no gazebo output) are rejected with `unsupported retired model <name>: no recon/gazebo output`, never an empty tree.

- [ ] **Step 1: Write the failing tests**

```python
def test_aos55_gazebo_model_tree_complete():
    # model.sdf + model.config exist; every meshes/*.stl|*.dae referenced by the SDF exists on disk
def test_aos55_meshes_match_origin_manifest():
    # SHA256 of each copied mesh equals convert-manifest.json entry; SDF mass/inertia equal drones/aos_5_5.jsonc Weight/moi
def test_aos55_mass_deviation_recorded():
    # SDF inertial mass (0.176 kg) vs Python params mass (0.626 kg): test documents both values and the
    # hover-thrust consequence (SDF lift target vs Python weight) instead of asserting equality
def test_aos55_battery_link_hidden():
    # battery cube link present (provenance) and the sync provenance log records it as
    # prefab-inactive/hidden-by-default (SDF 1.6 encodes no visibility flag, so the log — not the SDF — carries it)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/valento/Anaconda3/envs/rotorpy/bin/python -m pytest tests/test_velocidrone_gazebo_sync.py -q -k "aos55_gazebo or aos55_meshes or aos55_mass or aos55_battery"`
Expected: FAIL (`gazeboModels/aos55/` absent).

- [ ] **Step 3: Implement `scripts/sync_velocidrone_model.py` (origin root as argv/env `VELOCIDRONE_ORIGIN`, per-file SHA256 check, provenance log) and run `python scripts/sync_velocidrone_model.py aos55`**

- [ ] **Step 4: Run tests to verify they pass**

Run: full `tests/test_velocidrone_gazebo_sync.py -q`
Expected: PASS.

- [ ] **Step 5: Commit** (meshes are binary; one commit for script, one for model data)

```bash
git add scripts/sync_velocidrone_model.py tests/test_velocidrone_gazebo_sync.py
git commit -m "feat: add velocidrone gazebo model sync script"
git add gazeboModels/aos55/
git commit -m "feat: import AOS55 gazebo model and meshes from origin"
```

## Task 3: Prove multi-model sync on a second drone

**Files:**
- Modify: `scripts/sync_velocidrone_model.py` (only if a second model exposes a gap)
- Test: `tests/test_velocidrone_gazebo_sync.py`

**Interfaces:**
- Consumes: Task 2 script; origin model `7wonders`.
- Produces: `gazeboModels/7wonders/` tree; proof the mechanism is not AOS55-specific.

- [ ] **Step 1: Write the failing test**

```python
def test_second_model_syncs_and_matches_jsonc():
    # after syncing 7wonders: SDF inertial mass/moi equal drones/7_wonders.jsonc Weight/moi; model name is 7wonders
def test_second_model_rotor_pos_from_nodes():
    # velocidrone_rotor_positions() resolves 7wonders motor entries from its nodes.json via the same
    # Unity→FLU map as Task 1 (no per-model special cases in the helper)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/valento/Anaconda3/envs/rotorpy/bin/python -m pytest tests/test_velocidrone_gazebo_sync.py::test_second_model_syncs_and_matches_jsonc -q`
Expected: FAIL (`gazeboModels/7wonders/` absent).

- [ ] **Step 3: Run `python scripts/sync_velocidrone_model.py 7wonders`; extend the Task 1 helper to resolve any model's nodes.json motor entries; fix script gaps only (no per-model special cases)**

- [ ] **Step 4: Run test to verify it passes**

Run: full `tests/test_velocidrone_gazebo_sync.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add gazeboModels/7wonders/ scripts/sync_velocidrone_model.py tests/test_velocidrone_gazebo_sync.py
git commit -m "feat: sync 7wonders gazebo model via shared sync script"
```

## Task 4: Vendor and wire the actuator plugins (Classic + gz-sim)

**Files:**
- Create: `Dockerfiles/velocidrone_plugin/` (vendored Classic + GzSim sources, `rotor_physics.hpp`, `SOURCES`)
- Test: `tests/test_velocidrone_gazebo_sync.py`

**Interfaces:**
- Consumes: `src/GazeboClassic/VelocidroneClassicPlugin.cc/.hh`, `src/GzSim/` system sources, `physics-core/include/rotor_physics.hpp`, `physics-core/max_thrust.tsv`, SDF `<plugin name="velocidrone" filename="libvelocidrone_classic.so">` block with 4 `<rotor>` entries.
- Produces: vendored sources plus Docker build/run wiring that reuses the origin's own gates (`docker/build-classic.sh test`, `docker/build-gzsim.sh test`, `gz sdf -k`).

Scope: build + load only. The origin already verifies hover in both simulators (Meteor65 throttle 0.5375); reproducing that hover check here is a later plan. No new `build.sh` is invented: the plan reuses the origin's `docker/build-classic.sh` and `docker/build-gzsim.sh` entry points (run from the origin checkout), and this repo only vendors what the SITL image needs at runtime (plugin sources + SDF). SITL flight tuning is a later plan.

- [ ] **Step 1: Write the failing tests**

```python
def test_plugin_sources_vendored():
    # the vendored Classic + GzSim sources exist and match origin SHA256 recorded in a SOURCES file
def test_aos55_sdf_plugin_block_intact():
    # SDF has plugin name="velocidrone", 4 rotor entries with jointName motor_N_joint ↔ linkName prop_N, turningDirection ccw/cw/ccw/cw
def test_aos55_rotor_contract_matches_max_thrust():
    # SDF rotor comments (kv/R/prop geometry) and maxRpm/maxThrust trace to drones/aos_5_5.jsonc and physics-core/max_thrust.tsv
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/valento/Anaconda3/envs/rotorpy/bin/python -m pytest tests/test_velocidrone_gazebo_sync.py -q -k "plugin or rotor_contract"`
Expected: FAIL (vendored dir absent).

- [ ] **Step 3: Vendor the origin files verbatim; record origin SHAs + image digest in `Dockerfiles/velocidrone_plugin/SOURCES`; document the `gz sdf -k` + `build-classic.sh test` gate commands (run in Docker, results recorded in the test docstring)**

- [ ] **Step 4: Run tests to verify they pass**

Run: `tests/test_velocidrone_gazebo_sync.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Dockerfiles/velocidrone_plugin/ tests/test_velocidrone_gazebo_sync.py
git commit -m "feat: vendor velocidrone actuator plugins with origin build gates"
```

## Task 5: Sync the verbatim Cl tables into the Python propulsion chain

**Files:**
- Create: `rotorpy/vehicles/velocidrone_cl_tables/` data (`pcl*.tsv` copies + `PROVENANCE`) or extend `scripts/sync_velocidrone_model.py` with a `tables` mode
- Modify: `rotorpy/vehicles/velocidrone_propulsion.py` (`default_cl_table` loader)
- Test: `tests/test_velocidrone_gazebo_sync.py` (new cases; existing `tests/test_velocidrone_propulsion.py` keeps passing)

**Interfaces:**
- Consumes: `/home/valento/ReverseEng/Velocidrone/recon/tables/` (`pcl1..3.tsv`, `pclx1..3.tsv`, `cl_slope.tsv` + `*.provenance.json`; first 900 entries live, MS-NRBF float arrays). `cl_slope.tsv` (+ `test_cl_slope.py`) is synced alongside and wired only if the loader needs it beyond the 6 profile tables — the test pins `pcl2` values, and any `cl_slope` role must be evidenced from the origin before use.
- Produces: Python Cl lookup reading the verbatim tables (same `floor(|gamma|*572.95)` index law, clamped to table length); blade-profile selection (`blade_profile` 1/2/3 → profile file) matching `SettingsLoader.SelectProfileFile`.

Rationale: the origin recovered all 6 profiles verbatim with provenance; the Python port still ships a ramp substitute. This task replaces the single biggest remaining physics approximation with measured data. `default_cl_table` stays as fallback when tables are absent.

- [ ] **Step 1: Write the failing tests**

```python
def test_verbatim_cl_table_lookup():
    # lookup at 3 sample gammas equals recon/tables/pcl2.tsv values × ClMax × ClCoef (not the ramp substitute)
def test_blade_profile_selects_table():
    # blade_profile 2 loads profile2 file; provenance header recorded per table
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/valento/Anaconda3/envs/rotorpy/bin/python -m pytest tests/test_velocidrone_gazebo_sync.py -q -k "cl_table or blade_profile"`
Expected: FAIL (verbatim tables absent).

- [ ] **Step 3: Sync the 6 tables + provenance, wire the loader with profile selection, keep the substitute as fallback**

- [ ] **Step 4: Run tests to verify they pass, including the full existing propulsion suite**

Run: `tests/test_velocidrone_gazebo_sync.py tests/test_velocidrone_propulsion.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add rotorpy/vehicles/velocidrone_propulsion.py tests/test_velocidrone_gazebo_sync.py
git commit -m "feat: sync verbatim Cl tables from origin recon/tables"
```

---

## Self-Review

1. **Spec coverage:** origin README status mapped — 113-model SDF fleet + `gz sdf -k` (Task 2 import, Task 4 gate), both simulator modules with origin-verified hover (Task 4 vendors both; hover repro here deferred as stated), verbatim Cl tables with provenance (Task 5), `max_thrust.tsv` rotor contract (Task 4 test), Blender assembly review as geometry cross-check + known-defect fence (Task 1 triangulation, global constraints), retired-model + battery-hidden + texture + SDF-emission gaps fenced (constraints, Task 2 tests). Origin-internal IDA/bootstrap method (V-task workflow) is not imported — correctly out of scope.
2. **Step scan:** each step names one artifact or command with an Expected line; no bodies — implementer writes them.
3. **Type consistency:** `velocidrone_rotor_positions(model_id)` → dict `r1..r4` of FLU `np.array`; `sync_velocidrone_model.py <name>` → `gazeboModels/<name>/`; test names unique across tasks.
4. **Review Focus:** five failure modes listed above, each pinned to its owning task's test.
5. **Proportion:** plan is shorter than the origin spec it consumes; code appears only as test assertions.
