"""Focused tests for the velocidrone_betaflight controller (builder D)."""

import numpy as np
import pytest

from rotorpy.controllers.velocidrone_betaflight import VelocidroneBetaflight
from rotorpy.controllers.velocidrone_betaflight import gains
from rotorpy.controllers.velocidrone_betaflight.controller import gyro_to_betaflight
from rotorpy.controllers.velocidrone_betaflight.rates import (
    apply_betaflight_rates,
    rc_to_stick,
)
from rotorpy.vehicles.velocidrone_params import quad_params


def _state(w=None):
    return {"x": np.zeros(3), "v": np.zeros(3),
            "q": np.array([0, 0, 0, 1.0]),
            "w": np.zeros(3) if w is None else np.asarray(w, dtype=float)}


def test_package_gains_constants():
    assert gains.GYRO_TIME_CONSTANT == 60.0
    assert gains.MOTOR_MIN_US == 1000.0
    assert gains.MOTOR_MAX_US == 2000.0
    assert gains.MIN_THROTTLE_US == 1040.0
    assert gains.AIRMODE is True
    assert set(gains.PID_GAINS.keys()) == {"roll", "pitch", "yaw"}


def test_rc_center_stick_is_zero():
    assert np.allclose(rc_to_stick([1500, 1500, 1500, 1500]), np.zeros(4))


def test_rc_endpoints_clip():
    assert np.allclose(rc_to_stick([1000, 2000, 500, 2500]), [-1, 1, -1, 1])


def test_rates_symmetric_about_center():
    pos = apply_betaflight_rates([1600, 1500, 1500, 1500])
    neg = apply_betaflight_rates([1400, 1500, 1500, 1500])
    assert pos[0] == pytest.approx(-neg[0])
    assert pos[1] == pytest.approx(0.0)


def test_gyro_remap_and_lowpass_alpha():
    # RigidBodyDynamics.cs:25-32 GyroFiltered: stateful exponential low-pass,
    # out = (1 - a) * prev + a * mapped, a = dt * TimeConst (no clamp).
    out = gyro_to_betaflight(np.array([1.0, 2.0, 0.0]), 0.001)
    assert np.allclose(out, np.array([0.06, -0.12, 0.0]))
    prev = np.array([1.0, -2.0, 0.0])
    out2 = gyro_to_betaflight(np.array([1.0, 2.0, 0.0]), 0.001, _state=prev)
    assert np.allclose(out2, 0.94 * prev + 0.06 * np.array([1.0, -2.0, 0.0]))


def test_gyro_converges_to_mapped_input():
    state = np.zeros(3)
    for _ in range(1000):
        state = gyro_to_betaflight(np.array([1.0, 0.0, 0.0]), 0.002, _state=state)
    assert np.allclose(state, [1.0, 0.0, 0.0], atol=1e-6)


def test_update_gyro_state_persists():
    ctl = VelocidroneBetaflight(quad_params)
    w = np.array([1.0, 0.0, 0.0])
    ctl.update(0.0, _state(w), {"cmd_rates_dps": [0.0, 0.0, 0.0],
                               "cmd_throttle": 0.2, "dt": 0.002})
    first = ctl._gyro_state.copy()
    assert np.allclose(first, 0.12 * np.array([1.0, 0.0, 0.0]))
    ctl.update(0.002, _state(w), {"cmd_rates_dps": [0.0, 0.0, 0.0],
                                  "cmd_throttle": 0.2, "dt": 0.002})
    assert np.allclose(ctl._gyro_state, 0.88 * first + 0.12 * np.array([1.0, 0.0, 0.0]))


def test_pid_proportional_on_error():
    ctl = VelocidroneBetaflight(quad_params)
    out = ctl.pid_step([100.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.002)
    assert out[0] > 0.0
    assert out[1] == pytest.approx(0.0, abs=1e-9)


def test_pid_iterm_clamped():
    ctl = VelocidroneBetaflight(quad_params)
    for _ in range(10000):
        ctl.pid_step([1000.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.01)
    assert np.all(np.abs(ctl._iterm) <= gains.ITERM_LIMIT)


def test_pid_d_on_measurement():
    ctl = VelocidroneBetaflight(quad_params)
    ctl.pid_step([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.002)
    out = ctl.pid_step([0.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.002)
    assert out[0] < 0.0  # D opposes rising measurement


def test_mixer_armed_floor():
    ctl = VelocidroneBetaflight(quad_params)
    us = ctl.mixer_to_motor_us(0.0, np.zeros(3))
    assert np.all(us >= gains.MIN_THROTTLE_US)
    assert np.all(us <= gains.MOTOR_MAX_US)


def test_esc_linear_identity_default():
    ctl = VelocidroneBetaflight(quad_params)
    frac = ctl.esc_motor_map([1000.0, 1500.0, 2000.0, 1250.0])
    assert np.allclose(frac, [0.0, 0.5, 1.0, 0.25])


def test_esc_callable_override():
    ctl = VelocidroneBetaflight(quad_params, esc_curve=lambda f: f ** 2)
    frac = ctl.esc_motor_map([2000.0, 1500.0, 1000.0, 1000.0])
    assert np.allclose(frac, [1.0, 0.25, 0.0, 0.0])


def test_esc_table_override():
    # Propulsion/EscCurve.cs:10-27 Lookup: idx = floor(|x| * 999) clamped to
    # 0..999 (1000-entry semantics); NaN -> 0.
    lut = list(np.linspace(0.0, 1.0, 1000))
    ctl = VelocidroneBetaflight(quad_params, esc_curve=lut)
    frac = ctl.esc_motor_map([1000.0, 1500.0, 2000.0, 1000.0])
    assert frac[0] == pytest.approx(lut[0])
    assert frac[1] == pytest.approx(lut[499])  # floor(0.5 * 999)
    assert frac[2] == pytest.approx(lut[999])
    assert frac[3] == pytest.approx(lut[0])


def test_esc_table_tail_unread_and_nan_zero():
    lut = list(np.linspace(0.0, 1.0, 1024))
    lut[1000:] = [7.0] * 24  # samples 1000..1023 are never addressed
    ctl = VelocidroneBetaflight(quad_params, esc_curve=lut)
    # full throttle reads lut[999], never lut[1023] or the 7.0 tail.
    assert ctl.esc_motor_map([2000.0])[0] == pytest.approx(999.0 / 1023.0)
    assert ctl.esc_motor_map([float("nan")])[0] == pytest.approx(0.0)


def test_fractions_to_speeds_range():
    ctl = VelocidroneBetaflight(quad_params)
    speeds = ctl.fractions_to_speeds([0.0, 1.0, 0.5, 0.5])
    assert speeds[0] == pytest.approx(quad_params["rotor_speed_min"])
    assert speeds[1] == pytest.approx(quad_params["rotor_speed_max"])


def test_update_rc_path_returns_all_keys():
    ctl = VelocidroneBetaflight(quad_params)
    out = ctl.update(0.0, _state(), {"rc_1000_2000": [1500, 1500, 1500, 1500],
                                     "dt": 0.002})
    assert set(out.keys()) == {"cmd_motor_speeds", "cmd_motor_thrusts",
                               "cmd_thrust", "cmd_moment", "cmd_w",
                               "cmd_q", "cmd_v", "cmd_acc"}
    assert np.all(out["cmd_motor_speeds"] >= quad_params["rotor_speed_min"])
    assert np.all(out["cmd_motor_speeds"] <= quad_params["rotor_speed_max"])


def test_update_rate_throttle_path():
    ctl = VelocidroneBetaflight(quad_params)
    out = ctl.update(0.0, _state(), {"cmd_rates_dps": [30.0, 0.0, 0.0],
                                     "cmd_throttle": 0.2, "dt": 0.002})
    assert out["cmd_motor_speeds"].shape == (4,)
    assert np.all(np.isfinite(out["cmd_motor_speeds"]))


def test_update_hover_flat_output_matches_weight():
    ctl = VelocidroneBetaflight(quad_params)
    out = ctl.update(0.0, _state(), {"x": np.zeros(3), "yaw": 0.0, "dt": 0.002})
    speeds = out["cmd_motor_speeds"]
    assert np.allclose(speeds, speeds[0] * np.ones(4))  # symmetric
    weight = quad_params["mass"] * 9.81
    assert out["cmd_thrust"] == pytest.approx(weight, rel=0.05)


def test_cmd_speeds_route_through_multirotor():
    from rotorpy.vehicles.multirotor import Multirotor
    ctl = VelocidroneBetaflight(quad_params)
    vehicle = Multirotor(quad_params, control_abstraction="cmd_motor_speeds")
    out = ctl.update(0.0, _state(), {"x": np.zeros(3), "yaw": 0.0, "dt": 0.002})
    routed = vehicle.get_cmd_motor_speeds(_state(), out)
    assert np.allclose(routed, out["cmd_motor_speeds"])
