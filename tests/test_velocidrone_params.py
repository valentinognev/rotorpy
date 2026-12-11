"""Focused tests for velocidrone_params (TDD builder A, kept durable)."""

import numpy as np
import pytest

from rotorpy.vehicles.velocidrone_params import (
    AIRFRAME_MASS_EST,
    MODEL_ID,
    find_drone_properties_csv,
    load_velocidrone_model,
    quad_params,
    velocidrone_quad_params,
)


def test_default_model_identity():
    assert MODEL_ID == 89
    assert quad_params["vd_model_id"] == 89
    assert quad_params["vd_prop"]["blades"] == 3
    assert quad_params["vd_prop"]["dia_in"] == 5.0


def test_csv_loader_any_model_id_fallback(tmp_path):
    csv_path = tmp_path / "drone-properties.csv"
    csv_path.write_text(
        "name,model_id,section,key,value\n"
        "r1,7,prop,dia_in,5.0\n"
        "r2,7,motor,kv,2400.0\n"
    )
    model = load_velocidrone_model(model_id=7, csv_path=str(csv_path))
    assert model["from_csv"] is True
    assert model["model_id"] == 7


def test_csv_loader_bad_path_raises():
    with pytest.raises(ValueError):
        load_velocidrone_model(csv_path="/nonexistent/drone-properties.csv")


def test_inch_mm_conversions():
    assert quad_params["rotor_radius"] == pytest.approx(2.5 / 39.37)
    assert quad_params["vd_prop"]["chord_m"] == pytest.approx(0.013)
    assert quad_params["vd_prop"]["dia_m"] == pytest.approx(5.0 / 39.37)


def test_frame_moi_and_raw_vd_moi():
    assert quad_params["Ixx"] == pytest.approx(0.00175)
    assert quad_params["Iyy"] == pytest.approx(0.00175)
    assert quad_params["Izz"] == pytest.approx(0.00175)
    assert quad_params["vd_model_moi"] == pytest.approx(0.004)


def test_rotor_limits_min_throttle_and_cap():
    assert quad_params["rotor_speed_max"] == pytest.approx(2400 * 14.8 * 2 * np.pi / 60, rel=0.01)
    # RigidBodyDynamics.cs:58-60 MotorNormal = (motor - 1000) * 0.001, so the
    # model minthrottle 1040us (not the frame 1100us floor) sets the clip:
    # (1040 - 1000) / 1000 = 0.04 of free speed.
    assert quad_params["rotor_speed_min"] == pytest.approx(0.04 * 2400 * 14.8 * 2 * np.pi / 60, rel=0.01)
    assert quad_params["vd_frame_min_throttle_us"] == 1100
    assert quad_params["vd_model_min_throttle_us"] == 1040


def test_fast_ramp_tc_maps_to_tau_m():
    assert quad_params["tau_m"] == pytest.approx(2.0e-3)
    assert quad_params["vd_motor"]["msr_gain"] == pytest.approx(0.6)


def test_vd_drag_coefficients_from_area():
    assert quad_params["c_Dx"] == pytest.approx(0.52 * 0.014)
    assert quad_params["c_Dy"] == pytest.approx(0.87 * 0.014)
    assert quad_params["c_Dz"] == pytest.approx(0.3 * 0.014)
    assert quad_params["k_d"] == 0.0
    assert quad_params["k_h"] == 0.0


def test_hummingbird_key_superset():
    from rotorpy.vehicles.hummingbird_params import quad_params as hb
    assert set(hb.keys()) <= set(quad_params.keys())


def test_multirotor_construct_and_step():
    from rotorpy.vehicles.multirotor import Multirotor
    vehicle = Multirotor(quad_params)
    state = {"x": np.array([0, 0, 0]), "v": np.zeros(3),
             "q": np.array([0, 0, 0, 1.0]), "w": np.zeros(3),
             "wind": np.zeros(3),
             "rotor_speeds": np.full(4, 525.0)}
    out = vehicle.step(state, {"cmd_motor_speeds": np.full(4, 525.0)}, 0.002)
    assert np.all(np.isfinite(out["x"]))
    assert np.all(np.isfinite(out["rotor_speeds"]))


def test_mass_composition_uses_airframe_estimate():
    assert quad_params["mass"] == pytest.approx(0.176 + 4 * 0.025 + AIRFRAME_MASS_EST)


def test_jsonc_live_load_selects_fc_defaults():
    # fc_defaults prop_id 405 (5045 5x4.5x3) + battery_id 104 (4S 1300 mAh).
    import os
    from rotorpy.vehicles.velocidrone_params import find_drones_dir
    root = find_drones_dir()
    assert root is not None and os.path.isdir(root)
    model = load_velocidrone_model(drones_dir=root)
    assert model["from_jsonc"] is True
    assert model["from_csv"] is False
    assert model["prop"]["dia_in"] == pytest.approx(5.0)
    assert model["prop"]["pitch_in"] == pytest.approx(4.5)
    assert model["prop"]["blade_profile"] == 2
    assert model["prop"]["blade_profile_file"] == "pcl2.dat"
    assert model["prop_instance_id"] == 405
    assert model["battery"]["cells"] == 4
    assert model["battery"]["cell_ah"] == pytest.approx(1.3)
    assert model["battery"]["emulate"] is True
    assert model["battery_instance_id"] == 104


def test_jsonc_name_lookup_and_missing_dir_fallback():
    import os
    from rotorpy.vehicles.velocidrone_params import find_drones_dir
    root = find_drones_dir()
    by_name = load_velocidrone_model(model="AOS 5.5", drones_dir=root)
    assert by_name["from_jsonc"] is True
    assert by_name["model_id"] == 89
    fallback = load_velocidrone_model(drones_dir="/nonexistent/drones")
    assert fallback["from_jsonc"] is False
    assert fallback["from_csv"] is False
    assert fallback["prop"]["dia_in"] == pytest.approx(5.0)
    unknown = load_velocidrone_model(model_id=424242, drones_dir=root)
    assert unknown["from_jsonc"] is False
    assert unknown["prop"]["dia_in"] == pytest.approx(5.0)


def test_quad_params_exposes_jsonc_provenance():
    import os
    from rotorpy.vehicles.velocidrone_params import find_drones_dir
    root = find_drones_dir()
    qp = velocidrone_quad_params(drones_dir=root)
    assert qp["vd_from_jsonc"] is True
    assert qp["vd_batt"]["emulate"] is True
    assert qp["vd_prop"]["blade_profile_file"] == "pcl2.dat"
