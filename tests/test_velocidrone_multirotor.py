"""Tests for VelocidroneMultirotor VD force application, gravity, and wiring."""

import numpy as np
import pytest

from rotorpy.vehicles.velocidrone_multirotor import VelocidroneMultirotor


def _hover_state(speed=525.0):
    return {"x": np.zeros(3), "v": np.zeros(3),
            "q": np.array([0, 0, 0, 1.0]), "w": np.zeros(3),
            "wind": np.zeros(3),
            "rotor_speeds": np.full(4, speed)}


def test_default_gravity_stays_981_and_opt_in():
    # Dynamics.cs:29-30 BF branch (0,-9.8,0)*1.1 is a non-physical scaler:
    # default keeps 9.81; vd_gravity=10.78 reproduces Velocidrone heaviness.
    plain = VelocidroneMultirotor()
    assert plain.g == pytest.approx(9.81)
    heavy = VelocidroneMultirotor(vd_gravity=10.78)
    assert heavy.g == pytest.approx(10.78)
    assert np.allclose(heavy.weight, [0.0, 0.0, -heavy.mass * 10.78])


def test_propulsion_ready_flag_transitions():
    vehicle = VelocidroneMultirotor()
    assert vehicle._vd_propulsion_ready() is False
    vehicle.step_props([0.2, 0.2, 0.2, 0.2], 0.002)
    assert vehicle._vd_propulsion_ready() is True


def test_step_discharges_pack():
    # Pack voltage/SoC evolve on the normal Environment path (was static).
    vehicle = VelocidroneMultirotor()
    assert vehicle.pack_state["used_ah"] == pytest.approx(0.0)
    out = vehicle.step(_hover_state(),
                       {"cmd_motor_speeds": np.full(4, 525.0)}, 0.002)
    assert vehicle.pack_state["used_ah"] > 0.0
    assert np.all(np.isfinite(out["rotor_speeds"]))
    assert np.all(np.isfinite(out["x"]))


def test_neg_lift_reapplied_at_com():
    # Withheld y<0 lift sums and re-applies at the COM (zero moment).
    vehicle = VelocidroneMultirotor()
    for s, t in zip(vehicle.prop_states, [2.0, 2.0, -3.0, 2.0]):
        s["thrust"] = t
        s["motor_torque_Nm"] = 0.0
    speeds = np.zeros(4)  # seed thrust/yaw are zero: pure VD terms remain
    F, M = vehicle._apply_vd_propulsion(np.zeros(3), np.zeros(3), speeds)
    assert np.allclose(F, [0.0, 0.0, 3.0])  # applied 6.0 + neg -3.0
    assert np.all(np.isfinite(M))


def test_reaction_replaces_seed_yaw():
    # Symmetric equal torques cancel (X4 1,-1,1,-1); single-prop torque
    # adds motorTorque*TorqueScale about the thrust axis, never seed M_yaw.
    vehicle = VelocidroneMultirotor()
    for s in vehicle.prop_states:
        s["thrust"] = 0.0
        s["motor_torque_Nm"] = 0.1
    speeds = np.zeros(4)  # seed thrust/yaw are zero: pure VD terms remain
    F, M = vehicle._apply_vd_propulsion(np.zeros(3), np.zeros(3), speeds)
    assert np.allclose(F, np.zeros(3))
    assert np.allclose(M, np.zeros(3))  # reactions cancel symmetrically
    vehicle.prop_states[0]["motor_torque_Nm"] = 0.2
    F2, M2 = vehicle._apply_vd_propulsion(np.zeros(3), np.zeros(3), speeds)
    assert np.allclose(F2, np.zeros(3))
    # 10 * (0.2*1 + 0.1*-1 + 0.1*1 + 0.1*-1) = 1.0 about +z.
    assert np.allclose(M2, [0.0, 0.0, 1.0])


def test_seed_thrust_and_yaw_removed_not_added():
    # With zero VD thrust/torque, nonzero speeds leave only minus-seed.
    vehicle = VelocidroneMultirotor()
    for s in vehicle.prop_states:
        s["thrust"] = 0.0
        s["motor_torque_Nm"] = 0.0
    speeds = np.full(4, 525.0)
    F, M = vehicle._apply_vd_propulsion(np.zeros(3), np.zeros(3), speeds)
    assert F[2] == pytest.approx(-4 * 5.57e-06 * 525.0 ** 2)
    assert np.allclose(M, np.zeros(3))  # symmetric seed moments cancel
