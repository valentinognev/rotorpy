"""Focused tests for velocidrone_propulsion (TDD builder B, kept durable)."""

import math

import numpy as np
import pytest

from rotorpy.vehicles.velocidrone_propulsion import (
    TORQUE_SCALE,
    apply_prop,
    default_cl_table,
    discharge_cell,
    discharge_step,
    lookup_cl,
    make_pack_state,
    make_prop_state,
    motor_calc,
    prop_precalc,
    prop_reaction_Nm,
    recharge_pack,
    scale_raw_cl_table,
    step_prop,
)

P = {"dia_in": 5.0, "pitch_in": 4.5, "blades": 3,
     "cuff_chord_mm": 17.0, "tip_chord_mm": 11.0, "density": 0.06,
     "cd0": 0.03, "dcdbydcl2": 0.02, "clmax": 0.7, "clmin": -0.8,
     "dclbyalpha": 2.93, "inflow_tc": 4.0, "follow_tc": 2.0,
     "deform_min_rpm": 125.0, "deform_max_rpm": 155.0,
     "deform_pct": 15.0, "blade_profile": 2}
M = {"kv": 2400.0, "resistance": 0.04142, "efficiency": 0.85,
     "ilimit": 50.0, "noload_current": 0.7, "moi": 1e-8,
     "weight": 0.025, "torque_factor": 60.0, "msr_gain": 0.6}
ESC = {"accel_gain": 5e-5, "accel_limit": 0.0, "braking": True,
       "cutoff_v": 3.1, "fast_ramp_tc_ms": 2.0, "ilimit": 50.0,
       "boost": 1.0, "enable_3d": False}


def test_si_conversions_and_geometry():
    pre = prop_precalc(P)
    assert pre["radius_m"] == pytest.approx(2.5 / 39.37)
    assert pre["chord_m"] == pytest.approx(0.013)
    assert pre["disc_area"] == pytest.approx(math.pi * (5.0 / 39.37) ** 2 / 4.0)
    assert pre["solidity"] == pytest.approx(pre["blade_area"] / pre["disc_area"])
    assert pre["pitch_angle"] == pytest.approx((4.5 / 39.37) / (math.pi * 0.75 * 5.0 / 39.37))


def test_motor_kt_rpm_hand_values():
    mc = motor_calc(M, ESC, 14.8, 1.0, 1000.0)
    assert mc["kt"] == pytest.approx(60.0 * 1.0 * 0.85 / (math.pi * 2400.0))
    assert mc["rpm"] == pytest.approx(1000.0 * 30.0 / math.pi)
    assert mc["torque_Nm"] == pytest.approx(mc["kt"] * (mc["current_A"] - 0.7))


def test_motor_current_clamps_at_ilimit():
    mc = motor_calc(M, ESC, 14.8, 1.0, 0.0)
    assert mc["current_A"] == pytest.approx(50.0)
    # PropAero.cs:360-382 MotorCalc: current = |msr| * drive / Rtotal, so zero
    # throttle gives zero current and kt * (0 - NoLoad) torque.
    mc0 = motor_calc(M, ESC, 14.8, 0.0, 0.0)
    assert mc0["current_A"] == pytest.approx(0.0)
    assert mc0["torque_Nm"] == pytest.approx(-mc0["kt"] * 0.7)


def test_motor_backemf_falls_with_rpm():
    # PropAero.cs:366-372: emf = Rpm/Kv * 0.7 and msr tracks Rpm/(Kv*PackV),
    # so current and torque fall as the shaft approaches free speed.
    lo = motor_calc(M, ESC, 14.8, 1.0, 0.0)
    hi = motor_calc(M, ESC, 14.8, 1.0, 2500.0)
    assert hi["current_A"] < lo["current_A"]
    assert hi["torque_Nm"] < lo["torque_Nm"]
    assert hi["current_A"] >= 0.0


def test_lookup_index_rule():
    table = default_cl_table()
    gamma = 0.2  # rad -> idx floor(0.2*572.95)=114
    assert lookup_cl(table, gamma, cl_max=10.0, cl_min=-10.0) == pytest.approx(table[114])
    assert lookup_cl(table, 0.0, cl_max=10.0, cl_min=-10.0) == pytest.approx(table[0])


def test_lookup_clamps_to_table_and_coef():
    table = default_cl_table()
    assert lookup_cl(table, 10.0) == pytest.approx(0.7)  # idx past end, clamped
    assert lookup_cl(table, -10.0) == pytest.approx(-0.8)


def test_lookup_sign_flip():
    table = [0.5] * 900
    assert lookup_cl(table, 0.3) == pytest.approx(0.5)
    assert lookup_cl(table, -0.3) == pytest.approx(-0.5)


def test_lookup_nan_guarded():
    table = default_cl_table()
    assert math.isfinite(lookup_cl(table, float("nan")))
    assert lookup_cl(table, float("nan")) == pytest.approx(lookup_cl(table, math.radians(10.0)))


def test_hover_spinup_first_step():
    pack = make_pack_state()
    out = step_prop(P, M, ESC, pack, 1.0, 0.002, {"v_axial": 0.0})
    assert 1200.0 < out["omega"] < 2200.0
    assert math.isfinite(out["thrust_N"])
    assert out["current_A"] == pytest.approx(50.0)


def test_nan_gamma_stays_finite():
    pack = make_pack_state()
    out = step_prop(P, M, ESC, pack, 0.5, 0.002, {"v_axial": float("nan")})
    assert math.isfinite(out["thrust_N"])
    assert math.isfinite(out["omega"])


def test_3d_clamp_and_reverse():
    esc3d = dict(ESC, enable_3d=True)
    pack = make_pack_state()
    fwd = step_prop(P, M, esc3d, pack, 1.5, 0.002, {"v_axial": 0.0})
    assert fwd["omega"] >= 0.0  # clamped to [-1, 1], still forward
    rev = step_prop(P, M, esc3d, pack, -0.5, 0.01,
                    {"v_axial": 0.0}, state=make_prop_state())
    assert rev["thrust_N"] < 0.0
    plain = step_prop(P, M, ESC, pack, -0.5, 0.002, {"v_axial": 0.0})
    assert plain["thrust_N"] >= 0.0  # clamped to [0, 1]


def test_negative_thrust_withholding():
    held = apply_prop(-2.5, enable_3d=False)
    assert held["applied_N"] == 0.0
    assert held["lift_N"] == pytest.approx(-2.5)
    kept = apply_prop(1.5, enable_3d=False)
    assert kept == {"applied_N": 1.5, "lift_N": 0.0}
    passthrough = apply_prop(-2.5, enable_3d=True)
    assert passthrough["applied_N"] == pytest.approx(-2.5)


def test_discharge_equivalence_and_cutoff():
    pack = make_pack_state()
    currents = [5.0, 5.0, 5.0, 5.0]
    stepped = discharge_step(dict(pack), currents, 1.0)
    ref = {"cell_ah": 1.3, "used_ah": 0.0, "soc": 1.0,
           "flat_v": 3.0, "full_v": 4.2, "cutoff_v": 3.1}
    for _ in range(4):
        ref = discharge_cell(ref, 5.0, 0.25)
    assert stepped["used_ah"] == pytest.approx(ref["used_ah"], rel=1e-12)
    assert stepped["soc"] == pytest.approx(ref["soc"], rel=1e-12)
    assert stepped["voltage"] == pytest.approx(4 * ref["voltage"], rel=1e-12)
    dead = discharge_cell({"cell_ah": 1.3, "used_ah": 10.0, "soc": 0.0,
                           "flat_v": 3.0, "full_v": 4.2, "cutoff_v": 3.1},
                          50.0, 3600.0)
    assert dead["voltage"] == pytest.approx(3.1)
    assert scale_raw_cl_table([1.0, 2.0]) == [0.2, 0.4]


def test_wash_lag_is_rate_not_seconds():
    # PropAero.cs:473 a = dt * inflowTC (rate multiplier, not exp(-dt/TC)):
    # wash converges in ~1 s, not ~16 s.
    pack = make_pack_state()
    state = make_prop_state()
    for _ in range(50):  # 0.5 s at 100 Hz
        out = step_prop(P, M, ESC, pack, 0.5, 0.01, {"v_axial": 0.0}, state=state)
    vi = math.sqrt(abs(out["thrust_N"]) / (2.0 * 1.225 * math.pi * (5.0 / 39.37) ** 2 / 4.0))
    assert out["prop_wash"] == pytest.approx(vi, rel=0.3)


def test_emulate_flag_gates_discharge():
    # Propulsion.cs:115-122 PackState.Emulate default true; discharge no-op
    # when False. DB FlEqEmulateBattery=yes -> True; absent -> True.
    assert make_pack_state()["emulate"] is True
    assert make_pack_state(emulate=False)["emulate"] is False
    pack = make_pack_state(emulate=False)
    out = discharge_step(dict(pack), [50.0] * 4, 1.0)
    assert out["used_ah"] == pytest.approx(0.0)
    assert out["soc"] == pytest.approx(1.0)
    assert out["voltage"] == pytest.approx(pack["voltage"])
    live = discharge_step(make_pack_state(), [50.0] * 4, 1.0)
    assert live["used_ah"] > 0.0


def test_recharge_pack_clamps_and_noops():
    # BatteryPack.Recharge placeholder: non-positive inputs no-op, charge
    # clamped to spare capacity, voltage untouched until next discharge.
    pack = make_pack_state()
    assert recharge_pack(dict(pack), 0.0, 1.0)["used_ah"] == pytest.approx(0.0)
    assert recharge_pack(dict(pack), 1.0, 0.0)["used_ah"] == pytest.approx(0.0)
    drained = discharge_step(make_pack_state(), [20.0] * 4, 60.0)
    assert drained["used_ah"] > 0.0
    v_before = drained["voltage"]
    topped = recharge_pack(drained, 100.0, 3600.0)  # huge charge -> clamp
    assert topped["soc"] == pytest.approx(1.0)
    assert topped["used_ah"] == pytest.approx(0.0)
    assert topped["voltage"] == pytest.approx(v_before)


def test_prop_state_carries_motor_torque():
    # RigidBodyDynamics.cs:86-90 reaction needs per-prop motor torque.
    assert make_prop_state()["motor_torque_Nm"] == pytest.approx(0.0)
    pack = make_pack_state()
    state = make_prop_state()
    out = step_prop(P, M, ESC, pack, 1.0, 0.002, {"v_axial": 0.0}, state=state)
    assert state["motor_torque_Nm"] == pytest.approx(out["torque_Nm"])
    assert math.isfinite(state["motor_torque_Nm"])


def test_prop_reaction_sign_convention():
    # RigidBodyDynamics.cs:86-90 reactionX = flag ? -torque*10 : +torque*10.
    assert TORQUE_SCALE == pytest.approx(10.0)
    assert prop_reaction_Nm(0.5, spin_sign=1.0) == pytest.approx(5.0)
    assert prop_reaction_Nm(0.5, spin_sign=-1.0) == pytest.approx(-5.0)
    assert prop_reaction_Nm(0.5, spin_sign=1.0, reversed=True) == pytest.approx(-5.0)
    # 3D flip on omega < 0 reverses the reaction.
    assert prop_reaction_Nm(0.5, spin_sign=1.0, enable_3d=True, omega=-10.0) == pytest.approx(-5.0)
    assert prop_reaction_Nm(0.5, spin_sign=1.0, enable_3d=True, omega=10.0) == pytest.approx(5.0)


def test_apply_prop_nan_trim_deform():
    # PropApply :76-91: trim added before NaN guard, deform scales applied.
    nan_out = apply_prop(float("nan"))
    assert nan_out == {"applied_N": 0.0, "lift_N": 0.0}
    assert apply_prop(1.0, trim_N=0.5) == {"applied_N": 1.5, "lift_N": 0.0}
    assert apply_prop(2.0, deform_pct=50.0) == {"applied_N": 1.0, "lift_N": 0.0}
    assert apply_prop(-2.5, deform_pct=50.0)["lift_N"] == pytest.approx(-1.25)


def test_vrs_descending_vs_level():
    # PropAero.cs:480-500: fixed 0.01/call blend toward lateral factor,
    # VrsInflow = PropWash * blend * (modifier/100) when descending, else 0.1
    # (both scaled by WashAlign).
    pack = make_pack_state()
    level = step_prop(P, M, ESC, pack, 0.5, 0.01, {"v_axial": 0.0},
                      state=make_prop_state())
    assert level["vrs_inflow"] == pytest.approx(0.1 * (1.0 - 0.0 / 40.0))
    state = make_prop_state()
    out = None
    for _ in range(1200):
        out = step_prop(P, M, ESC, pack, 0.5, 0.01, {"v_axial": -14.0}, state=state)
    assert out["vrs_blend"] == pytest.approx(1.0, abs=0.05)  # no lateral -> latMag 1
    wash_align = 1.0 - 14.0 / 40.0
    assert out["vrs_inflow"] == pytest.approx(out["prop_wash"] * wash_align, rel=0.1)
    climb = step_prop(P, M, ESC, pack, 0.5, 0.01, {"v_axial": 5.0},
                      state=make_prop_state())
    assert climb["vrs_inflow"] == pytest.approx(0.1 * (1.0 - 5.0 / 40.0))
