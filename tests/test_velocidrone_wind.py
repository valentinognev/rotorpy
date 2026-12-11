"""Focused tests for the Velocidrone wind port (WindModel.cs + Wind.cs)."""

import math

import numpy as np
import pytest

from rotorpy.wind.velocidrone_wind import VelocidroneWind


def test_speed_at_log_law_hand_value():
    # fric = speed*KAPPA/ln(10/roughness); profile = fric/KAPPA*ln(r).
    w = VelocidroneWind(speed=5.0, roughness=0.1)
    assert w.speed_at(1.0) == pytest.approx(2.5)  # r = 10 -> 5/ln(100)*ln(10)
    assert w.speed_at(0.0) == pytest.approx(0.0)  # r <= 1 -> 0
    assert VelocidroneWind(speed=0.0).speed_at(100.0) == pytest.approx(0.0)
    assert VelocidroneWind(speed=5.0, roughness=0.0).speed_at(100.0) == pytest.approx(0.0)
    assert VelocidroneWind(speed=5.0, roughness=0.1).SpeedAt(1.0) == pytest.approx(2.5)


def test_gust_tables_preserve_unread_slot():
    assert len(VelocidroneWind.GUST_FREQ) == 15
    assert len(VelocidroneWind.GUST_AMP) == 15
    assert VelocidroneWind.N_GUST == 14  # loop reads 0..13; index 14 stored, unread


def test_gust_update_deterministic_and_gated():
    # WindModel.cs:72-90: gated on |t - LastT| > 0.01, phases replace Unity Random.
    w = VelocidroneWind(speed=5.0, turbulence=1.0, phase_a=0.0, phase_b=0.0)
    assert w.gust_x == pytest.approx(0.0)  # untouched until the gate passes
    w.gust_update(0.005)  # within gate of last_t=0 -> unchanged
    assert w.gust_x == pytest.approx(0.0)
    calm = VelocidroneWind(speed=5.0, turbulence=0.0)
    calm.gust_update(1.0)
    assert calm.gust_x == pytest.approx(1.0)  # gx * 0 + 1
    assert calm.gust_z == pytest.approx(0.0)
    w.gust_update(1.0)
    gx, gz = w.gust_x, w.gust_z
    assert math.isfinite(gx) and math.isfinite(gz)
    w2 = VelocidroneWind(speed=5.0, turbulence=1.0, phase_a=0.0, phase_b=0.0)
    w2.gust_update(1.0)
    assert (gx, gz) == (w2.gust_x, w2.gust_z)
    w.gust_update(1.005)  # within gate -> unchanged
    assert (w.gust_x, w.gust_z) == (gx, gz)


def test_disabled_returns_stale_cache():
    # Live WindState path: disabled returns (CachedX, 0, CachedZ).
    w = VelocidroneWind(speed=5.0, enabled=False)
    out = w.get_wind(10.0, 3.0)
    assert np.allclose(out, np.zeros(3))
    w2 = VelocidroneWind(speed=5.0, enabled=True)
    live = w2.get_wind(10.0, 3.0)
    assert not np.allclose(live, np.zeros(3))
    w2.enabled = False
    assert np.allclose(w2.get_wind(99.0, 99.0), live)  # stale cache
    assert w2.GetWind(99.0, 99.0)[1] == pytest.approx(0.0)


def test_update_template_interface_and_axis_map():
    # Template update(t, position); VD (X,0,Z) -> world (x=X, y=Z, z=0),
    # height h = position[2] (ENU altitude).
    w = VelocidroneWind(speed=5.0, base_angle=0.0, direction=0.0)
    pos = np.array([0.0, 0.0, 1.0])
    world = w.update(1.0, pos)
    vd = w.get_wind(1.0, 1.0)  # gate reuses the same cached vector
    assert world.shape == (3,)
    assert not np.allclose(world, np.zeros(3))
    assert world[0] == pytest.approx(vd[0])
    assert world[1] == pytest.approx(vd[2])
    assert world[2] == pytest.approx(0.0)
    assert math.isfinite(w.current_wind())
    assert w.current_wind() == pytest.approx(float(np.linalg.norm([vd[0], vd[2]])))


def test_effective_velocity_is_v_plus_w():
    # DragInjection port: use ONLY for direct step_drag calls with inertial
    # body velocity, never before storing state['wind'] (RotorPy subtracts).
    v = np.array([1.0, 0.0, 0.0])
    wvec = np.array([0.0, 2.0, 0.0])
    assert np.allclose(VelocidroneWind.effective_velocity(v, wvec), [1.0, 2.0, 0.0])
