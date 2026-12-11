"""Focused tests for velocidrone_aero (TDD builder C, kept durable)."""

import numpy as np
import pytest

from rotorpy.vehicles.velocidrone_aero import AOS55_FRAME, step_drag


def test_defaults_match_aos55_frame():
    assert AOS55_FRAME["xarea"] == pytest.approx(0.52)
    assert AOS55_FRAME["drag_coef"] == pytest.approx(0.014)
    assert AOS55_FRAME["lift_coef"] == pytest.approx(0.0036)


def test_zero_velocity_zero_force():
    out = step_drag(None, np.zeros(3), 10.0)
    assert np.allclose(out["force_body_N"], np.zeros(3))
    assert np.allclose(out["lift_body_N"], np.zeros(3))


def test_drag_opposes_motion():
    out = step_drag(None, np.array([5.0, 0.0, 0.0]), 100.0)
    assert out["force_body_N"][0] < 0.0
    assert out["force_body_N"][1] == pytest.approx(0.0)


def test_wind_added_to_velocity():
    still = step_drag(None, np.zeros(3), 100.0)
    windy = step_drag(None, np.zeros(3), 100.0, wind_body=np.array([5.0, 0, 0]))
    assert np.allclose(still["force_body_N"], np.zeros(3))
    assert windy["force_body_N"][0] < 0.0


def test_legacy_path_is_per_axis_quadratic():
    v = np.array([4.0, 0.0, 0.0])
    out = step_drag(None, v, 100.0, use_new_drag=False)
    expect = -0.52 * 0.014 * 4.0 * v
    assert np.allclose(out["force_body_N"], expect)


def test_drag_capped_at_5pct_thrust():
    out = step_drag(None, np.array([30.0, 0.0, 0.0]), 1.0)
    assert float(np.linalg.norm(out["force_body_N"])) <= 0.05 * (1.0 + 1e-9)


def test_no_cap_when_thrust_zero():
    capped = step_drag(None, np.array([30.0, 0.0, 0.0]), 1.0)
    uncapped = step_drag(None, np.array([30.0, 0.0, 0.0]), 0.0)
    assert np.linalg.norm(uncapped["force_body_N"]) > np.linalg.norm(capped["force_body_N"])


def test_lift_induced_law_above_3ms():
    # RigidBodyDynamics.cs:143-152 InducedLift: b = 0.05*T,
    # min(b, 0.05*T^2/speed^2), applied along -up (FLU -z).
    cruise = step_drag(None, np.array([5.0, 0.0, 0.0]), 100.0)
    assert cruise["lift_body_N"][2] == pytest.approx(-5.0)
    fast = step_drag(None, np.array([20.0, 0.0, 0.0]), 100.0)
    assert fast["lift_body_N"][2] == pytest.approx(-0.05 * 100.0 * 100.0 / 400.0)
    assert fast["lift_body_N"][0] == pytest.approx(0.0)
    assert fast["lift_body_N"][1] == pytest.approx(0.0)


def test_lift_static_branch_below_3ms():
    # RigidBodyDynamics.cs:154-159 InducedStatic: vel * -staticCoef.
    # AOS 5.5 static_drag is 0.0, so the default frame gives zero lift.
    hover = step_drag(None, np.array([1.0, 0.0, 0.0]), 100.0)
    assert np.allclose(hover["lift_body_N"], np.zeros(3))
    d = dict(AOS55_FRAME, static_drag=0.1)
    out = step_drag(d, np.array([1.0, 0.0, 0.0]), 100.0)
    assert np.allclose(out["lift_body_N"], np.array([-0.1, 0.0, 0.0]))


def test_speed_override():
    a = step_drag(None, np.array([5.0, 0.0, 0.0]), 100.0)
    b = step_drag(None, np.array([5.0, 0.0, 0.0]), 100.0, speed_ms=10.0)
    assert not np.allclose(a["force_body_N"], b["force_body_N"])


def test_static_branch_below_3ms():
    d = dict(AOS55_FRAME, static_drag=0.1)
    out = step_drag(d, np.array([1.0, 0.0, 0.0]), 100.0)
    assert np.allclose(out["force_body_N"], np.array([-0.1, 0.0, 0.0]))


def test_effective_area_key():
    v = np.array([1.0, 2.0, 3.0])
    out = step_drag(None, v, 100.0)
    speed = float(np.linalg.norm(v))
    expect = (0.52 * 1.0 + 0.87 * 2.0 + 0.3 * 3.0) / speed
    assert out["effective_area"] == pytest.approx(expect)
    assert set(out.keys()) == {"force_body_N", "lift_body_N", "effective_area"}


def test_effective_area_zero_at_rest():
    out = step_drag(None, np.zeros(3), 100.0)
    assert out["effective_area"] == pytest.approx(0.0)


def test_expo_is_smoothstep_not_exp():
    # RigidBodyDynamics.cs:127-129: s = t^2(3-2t), coef = dragCoef + expoDrag*(1-s).
    d = dict(AOS55_FRAME, static_drag=0.0)
    lo = step_drag(d, np.array([0.1, 0.0, 0.0]), 1e9)
    hi = step_drag(d, np.array([100.0, 0.0, 0.0]), 1e9)
    # Low speed: full expo contribution; high speed: expo faded to drag_coef.
    q_lo = 0.5 * 1.225 * 0.1
    q_hi = 0.5 * 1.225 * 100.0
    # t = 0.1/15 -> s ~ t^2(3-2t); t = 1 -> s = 1.
    t = 0.1 / 15.0
    s = t * t * (3.0 - 2.0 * t)
    expect_lo = q_lo * 0.52 * (0.014 + 0.005 * (1.0 - s)) * 0.1
    expect_hi = q_hi * 0.52 * 0.014 * 100.0
    assert abs(lo["force_body_N"][0]) == pytest.approx(expect_lo, rel=1e-9)
    assert abs(hi["force_body_N"][0]) == pytest.approx(expect_hi, rel=1e-9)


def test_old_drag_scalar_path():
    # RigidBodyDynamics.cs:134-141 OldDrag: k = -|mag|*mag*tarea*staticCoef.
    v = np.array([3.0, 4.0, 0.0])  # off-axis: scalar vs per-axis differ
    speed = 5.0
    out = step_drag(None, v, 1e9, use_new_drag=False, old_drag=True)
    a_eff = (0.52 * 3.0 + 0.87 * 4.0) / speed
    k = -abs(speed) * speed * a_eff * 0.014
    assert np.allclose(out["force_body_N"], k * (v / speed))
    # Distinct from the Drag1 per-axis legacy path.
    legacy = step_drag(None, v, 1e9, use_new_drag=False)
    assert not np.allclose(out["force_body_N"], legacy["force_body_N"])


def test_ducted_fade_scales_fx_fy_only():
    # RigidBodyDynamics.cs:119-124: fade scales Unity Z/X areas only.
    v = np.array([2.0, 2.0, 2.0])
    plain = step_drag(None, v, 1e9)
    duct = step_drag(None, v, 1e9, ducted=True, duct_factor=2.0, duct_fade=15.0)
    assert np.linalg.norm(duct["force_body_N"]) > np.linalg.norm(plain["force_body_N"])
    far = step_drag(None, np.array([30.0, 0.0, 0.0]), 1e9,
                    ducted=True, duct_factor=2.0, duct_fade=15.0)
    near_plain = step_drag(None, np.array([30.0, 0.0, 0.0]), 1e9)
    assert np.allclose(far["force_body_N"], near_plain["force_body_N"])
