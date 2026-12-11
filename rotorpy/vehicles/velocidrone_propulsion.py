"""Velocidrone propulsion chain (motor + propeller + battery).

Pure python/numpy port of the Velocidrone per-prop physics (PropAero.cs
Execute :398-549): back-EMF/msr motor loop, shaft integration against
blade-element prop torque, momentum washTarget law, linear-ratio gamma with
a 900-entry Cl table, latched VRS branch, rate-form prop-wash lag, ESC
accel limits, and negative-lift withholding. No deform scaling is applied
(deformMin/Max have no consumer in PropAero.cs).

State-in/state-out dicts so a Multirotor subclass stays functional.
SI units in/out. G = 9.81.
"""

import math

import numpy as np

G = 9.81
RHO = 1.225
CL_TABLE_N = 900
DEG_PER_IDX = 572.95  # decideg-per-rad scale used by the Cl lookup


def prop_precalc(p):
    """Derived SI quantities from a ``vd_prop``-style dict.

    Keys used: dia_in (or dia_m), pitch_in (or pitch_m), blades,
    cuff_chord_mm/tip_chord_mm (or chord_m), density.
    """
    dia_m = p.get("dia_m", p["dia_in"] / 39.37)
    radius_m = 0.5 * dia_m
    pitch_m = p.get("pitch_m", p["pitch_in"] / 39.37)
    blades = int(p["blades"])
    chord_m = p.get("chord_m", (2.0 * p["tip_chord_mm"] + p["cuff_chord_mm"]) / 3.0 / 1000.0)
    density = p["density"]
    disc_area = math.pi * dia_m ** 2 / 4.0
    blade_area = blades * chord_m * dia_m / 4.0
    solidity = blade_area / disc_area
    pitch_angle = pitch_m / (math.pi * 0.75 * dia_m)
    prop_moi = 6.0 * blades * density * chord_m ** 2 * dia_m ** 3
    drag_power_factor = blades * RHO * chord_m * dia_m ** 4 / 128.0
    return {
        "dia_m": dia_m, "radius_m": radius_m, "pitch_m": pitch_m,
        "chord_m": chord_m, "blades": blades,
        "disc_area": disc_area, "blade_area": blade_area,
        "solidity": solidity, "pitch_angle": pitch_angle,
        "prop_moi": prop_moi, "drag_power_factor": drag_power_factor,
    }


def default_cl_table(kind="ramp"):
    """900-entry 0.1deg Cl table substitute (StreamingAssets pcl*.dat absent)."""
    n = CL_TABLE_N
    if kind == "flat":
        return [1.0] * n
    return [min(1.0, (i + 1) / 300.0) for i in range(n)]


def scale_raw_cl_table(raw_values):
    """Apply the .dat value*0.2 rule to raw table entries."""
    return [float(v) * 0.2 for v in raw_values]


def lookup_cl(table, gamma_rad, cl_max=0.7, cl_min=-0.8):
    """Cl lookup: idx=floor(|gamma|*572.95), sign flip for gamma<0.

    NaN gamma is guarded to 10 degrees. Result clamped to [cl_min, cl_max].
    """
    if gamma_rad is None or (isinstance(gamma_rad, float) and math.isnan(gamma_rad)):
        gamma_rad = math.radians(10.0)
    try:
        if np.isnan(gamma_rad):
            gamma_rad = math.radians(10.0)
    except TypeError:
        pass
    idx = int(math.floor(abs(float(gamma_rad)) * DEG_PER_IDX))
    idx = max(0, min(len(table) - 1, idx))
    base = float(table[idx])
    cl = base if float(gamma_rad) >= 0 else -base
    return max(cl_min, min(cl_max, cl))


def motor_calc(m, esc, voltage_V, throttle01, omega_rad_s, cutoff=False,
               pack_r=0.0):
    """Motor operating point (PropAero.cs:360-395 MotorCalc port).

    kt = TF*Boost*Eff/(pi*KV); emf = Rpm/Kv*0.7; msr loop gain
    MsrGain*(throttle - Rpm/(Kv*PackV)) clamped to +-1 (micro branch; the
    non-micro ``(Rpm - 2000)`` offset is selected with ``is_micro: False``);
    drive = PackV - emf (or -emf when coasting without braking);
    current = |msr|*drive/Rtotal clamped to the 0.75/0.25 CurrentLimit blend;
    torque = kt*(I - NoLoad) (3D: sign-aware NoLoad). Rtotal = winding R +
    esc resistance (``esc_resistance``, absent from the DB -> 0) + pack R.
    ``cutoff`` (pack below cutoff_v*cells) forces zero current.
    rpm = omega*30/pi.
    """
    kv = float(m["kv"])
    tf = float(m.get("torque_factor", 60.0))
    eff = float(m.get("efficiency", 0.85))
    boost = float(esc.get("boost", m.get("boost", 1.0)))
    current_limit = float(m.get("ilimit", 50.0))
    esc_ilimit = float(esc.get("ilimit", current_limit))
    noload = float(m.get("noload_current", 0.7))
    msr_gain = float(m.get("msr_gain", esc.get("msr_gain", 0.6)))
    braking = bool(esc.get("braking", True))
    is_micro = bool(m.get("is_micro", esc.get("is_micro", True)))
    esc_r = float(esc.get("esc_resistance", 0.0))
    enable_3d = bool(esc.get("enable_3d", False))
    throttle01 = max(0.0, min(1.0, float(throttle01)))
    pack_v = float(voltage_V)
    rpm = float(omega_rad_s) * 30.0 / math.pi
    kt = tf * boost * eff / (math.pi * kv)
    r_total = float(m.get("resistance", 0.0)) + esc_r + float(pack_r)
    if r_total <= 0.0:
        r_total = 1e-9
    icap = 0.75 * current_limit + 0.25 * esc_ilimit
    emf = rpm / kv * 0.7
    if is_micro:
        msr = msr_gain * (throttle01 - rpm / (kv * pack_v)) if pack_v > 0 else 0.0
    else:
        msr = msr_gain * (throttle01 - (rpm - 2000.0) / (kv * pack_v)) if pack_v > 0 else 0.0
    msr = max(-1.0, min(1.0, msr))
    if braking or msr >= 0.0:
        drive = pack_v - emf
    else:
        drive = 0.0 - emf
    if enable_3d:
        current = msr * drive / r_total
    else:
        current = abs(msr) * drive / r_total
    current = max(-icap, min(icap, current))
    if cutoff:
        current = 0.0
    if enable_3d:
        s = 0.0 if current == 0.0 else math.copysign(1.0, current)
        torque = kt * (current - s * noload)
    else:
        torque = kt * (current - noload)
    return {"torque_Nm": torque, "current_A": current, "rpm": rpm, "kt": kt,
            "msr": msr, "emf_V": emf, "drive_V": drive}


def make_prop_state():
    """Per-prop state keys evolved by :func:`step_prop`."""
    return {"Omega": 0.0, "PropWash": 0.0, "VrsInflow": 0.0,
            "VrsBlend": 0.0, "WashAlign": 0.0, "thrust": 0.0,
            "motor_torque_Nm": 0.0}


def make_pack_state(cells=4, voltage=14.8, cell_ah=1.3, cell_r=0.003,
                    emulate=True):
    """Battery pack state with soc-tracked open-circuit voltage.

    ``emulate`` mirrors ``PackState.Emulate`` (Propulsion.cs): default True
    per DB ``FlEqEmulateBattery=yes``; ``discharge_step`` is a no-op when False.
    """
    return {"cells": cells, "voltage": float(voltage),
            "cell_ah": float(cell_ah), "cell_r": float(cell_r), "soc": 1.0,
            "used_ah": 0.0, "flat_v": 3.0, "full_v": 4.2,
            "emulate": bool(emulate)}


def step_prop(p, m, esc, pack, throttle, dt, body, state=None, cl_table=None):
    """Advance one prop by ``dt``. Returns dict(thrust_N, torque_Nm, omega,
    prop_wash, vrs_inflow, vrs_blend, current_A) and evolves ``state``.

    Ports PropAero.cs:398-549 Execute (single-step law; the 20x substep loop
    below integrates only the shaft against blade-element torque).
    ``body`` keys: v_axial (m/s, up-positive axial velocity), v_horiz (m/s
    lateral speed magnitude). ``pack`` may be a dict (voltage/cells/cell_r
    keys) or a raw voltage float. ``p`` options: vrs (default True),
    vrs_modifier (default 100.0), ground_effect (default 0.0, field-default
    per PropAero.cs D5), thrust_accel_mod (default 1.0), component_group
    (quadtype gamma floor only when 2). ``follow_tc`` is accepted for API
    compatibility but unused (the C# InflowFollowTC consumer is the
    quaternion slerp at :501, unportable without attitude). No deform
    scaling is applied: deformMin/Max have no consumer in PropAero.cs.
    """
    if state is None:
        state = make_prop_state()
    if cl_table is None:
        cl_table = default_cl_table()
    pre = prop_precalc(p)
    R = pre["radius_m"]
    dia_m = pre["dia_m"]
    area = pre["disc_area"]
    blade_area = pre["blade_area"]
    cd0 = float(p.get("cd0", 0.03))
    dcd = float(p.get("dcdbydcl2", 0.02))
    inflow_tc = float(p.get("inflow_tc", 4.0))
    ground_effect = float(p.get("ground_effect", 0.0))
    thrust_accel_mod = float(p.get("thrust_accel_mod", 1.0))
    vrs_on = bool(p.get("vrs", True))
    vrs_modifier = float(p.get("vrs_modifier", 100.0))
    comp_group = p.get("component_group", 0)

    enable_3d = bool(esc.get("enable_3d", False))
    if enable_3d:
        throttle = max(-1.0, min(1.0, float(throttle)))
    else:
        throttle = max(0.0, min(1.0, float(throttle)))

    if isinstance(pack, dict):
        voltage = float(pack["voltage"])
        cells = int(pack.get("cells", 4))
        pack_r = cells * float(pack.get("cell_r", 0.0))
        cutoff_v = float(esc.get("cutoff_v", 3.1))
        cutoff = voltage <= cutoff_v * cells
    else:
        voltage = float(pack)
        pack_r = 0.0
        cutoff = False
    v_axial = float(body.get("v_axial", 0.0))
    v_lat = abs(float(body.get("v_horiz", 0.0)))

    accel_limit = float(esc.get("accel_limit", 0.0) or 0.0)
    inertia = pre["prop_moi"] + float(m.get("moi", 1e-8))

    omega = float(state["Omega"])
    thrust_prev = float(state.get("thrust", 0.0))
    wash_align = float(state.get("WashAlign", 0.0))
    n_sub = 20
    h = dt / n_sub
    current = 0.0
    m_torque = 0.0
    for _ in range(n_sub):
        mc = motor_calc(m, esc, voltage, abs(throttle), omega,
                        cutoff=cutoff, pack_r=pack_r)
        signed = math.copysign(mc["torque_Nm"], throttle) if enable_3d else mc["torque_Nm"]
        m_torque = signed
        current = mc["current_A"]
        # Gamma port (:406-423): previous-step wash/VRS feed the inflow;
        # LINEAR ratio (no atan), bladeSpeed floor, quadtype floor.
        inflow = (v_axial + state["VrsInflow"]
                  + state["PropWash"] * wash_align * ground_effect * thrust_accel_mod)
        blade_speed = max(0.4 * dia_m * abs(omega), 0.1)
        gamma = pre["pitch_angle"] - inflow / blade_speed
        if comp_group == 2 and throttle > 0.1:
            gamma = max(gamma, 0.05)
        cl = lookup_cl(cl_table, gamma,
                       cl_max=float(p.get("clmax", 0.7)),
                       cl_min=float(p.get("clmin", -0.8)))
        cd = cd0 + dcd * cl * cl
        q = 0.5 * RHO * blade_speed * blade_speed
        thrust_prev = q * blade_area * cl
        prop_torque = q * blade_area * cd * 0.7 * R
        alpha = (m_torque - math.copysign(prop_torque, omega) if omega != 0
                 else m_torque) / inertia
        if accel_limit > 0:
            alpha = max(-accel_limit, min(accel_limit, alpha))
        omega = omega + h * alpha
        if not enable_3d and omega < 0:
            omega = 0.0
    state["Omega"] = omega

    # Momentum washTarget law (:429-472): signed vi, vc clamp +-8, Vrs /
    # non-Vrs descent branches, lateral attenuation.
    vi = math.sqrt(abs(thrust_prev) / (2.0 * RHO * area))
    if thrust_prev < 0.0:
        vi = -vi
    if vi == 0.0 or math.isnan(v_axial) or math.isnan(vi):
        wash_target = 0.0
    else:
        vc = v_axial / vi
        vc = max(-8.0, min(8.0, vc))
        if vc > 0.0:
            wash_target = vi * math.pow(1.414, -vc)
        elif not vrs_on:
            wash_target = vi if vc >= -2.0 else vi * math.pow(2.0, 2.0 + vc)
        else:
            wash_target = vi * math.pow(1.414, vc)
            wash_target = max(-50.0, min(50.0, wash_target))
    wash_target /= 1.0 + v_lat * v_lat / 80.0
    a = min(1.0, dt * inflow_tc) if inflow_tc > 0 else 1.0
    if not math.isnan(wash_target):
        state["PropWash"] = (1.0 - a) * state["PropWash"] + a * wash_target
        state["PropWash"] = max(-5.0, min(15.0, state["PropWash"]))

    # VRS latched law (:480-500): fixed 0.01/call blend, PropWash-scaled
    # inflow when descending, 0.1 fallback; all scaled by WashAlign (:508).
    blend_rate = 0.01
    if v_axial < 0.0 and vrs_on and not math.isnan(v_axial):
        lat_mag = 1.0 - v_lat / (1.0 + v_lat)
        state["VrsBlend"] = ((1.0 - blend_rate) * state["VrsBlend"]
                             + blend_rate * lat_mag)
        if v_axial < -(state["PropWash"]) * 0.1:
            vrs_raw = state["PropWash"] * state["VrsBlend"] * (vrs_modifier / 100.0)
        else:
            vrs_raw = 0.1
        vrs_raw = max(-15.0, min(15.0, vrs_raw))
    else:
        vrs_raw = 0.1
    w_align = 1.0 - abs(v_axial) / 40.0
    if not math.isnan(w_align):
        state["WashAlign"] = max(0.0, min(1.0, w_align))
    state["VrsInflow"] = vrs_raw * state["WashAlign"]

    mc = motor_calc(m, esc, voltage, abs(throttle), omega,
                    cutoff=cutoff, pack_r=pack_r)
    thrust = thrust_prev
    if enable_3d and omega < 0.0:
        # PropApply :87-88 parity: reversed flag flips when omega < 0.
        thrust = -thrust
    if not enable_3d and thrust < 0 and throttle >= 0:
        thrust = 0.0
    state["thrust"] = thrust
    state["motor_torque_Nm"] = m_torque
    return {"thrust_N": thrust, "torque_Nm": m_torque, "omega": omega,
            "prop_wash": state["PropWash"], "vrs_inflow": state["VrsInflow"],
            "vrs_blend": state["VrsBlend"], "current_A": current}


TORQUE_SCALE = 10.0  # RigidBodyDynamics.cs:21 (reactionX = torque * 10).


def prop_reaction_Nm(motor_torque_Nm, spin_sign=1.0, reversed=False,
                     omega=0.0, enable_3d=False):
    """Per-prop reaction torque about the thrust axis (RigidBodyDynamics.cs:86-90).

    ``flag`` starts as ``reversed`` and flips when 3D is enabled and the shaft
    runs backwards (``omega < 0``); the hub reaction is then
    ``-/+ motorTorque * TorqueScale``. ``spin_sign`` (+1/-1 rotor sense)
    alternates the sign across props; the caller passes rotor_dir so the
    port reproduces the base M_yaw sign pattern (yaw-step check still open).
    """
    flag = bool(reversed)
    if bool(enable_3d) and float(omega) < 0.0:
        flag = not flag
    signed = float(spin_sign) * float(motor_torque_Nm)
    return (-signed if flag else signed) * TORQUE_SCALE


def apply_prop(thrust_N, enable_3d=False, trim_N=0.0, deform_pct=0.0):
    """PropApply port (RigidBodyDynamics.cs:71-91): trim, NaN guard, negLift, deform.

    ``trim`` is added before the NaN guard (:76-81; live trim value is
    unresolved, defaults to 0). NaN input yields zeros (hasForce=false).
    Negative thrust is withheld and reported as lift for COM re-application
    (NegLiftForce :93-97). ``deform_pct`` scales the applied thrust
    (:85 ``y *= 1 - deformPct/100``); PropAero.cs has no consumer driving it,
    so the default 0.0 is a no-op factor of 1.0. 3D thrust-sign flip on
    ``omega < 0`` (:86-88) already happens in ``step_prop``; not repeated here.
    """
    y = float(thrust_N) + float(trim_N)
    if not math.isfinite(y):
        return {"applied_N": 0.0, "lift_N": 0.0}
    y = y * (1.0 - float(deform_pct) / 100.0)
    if enable_3d:
        return {"applied_N": y, "lift_N": 0.0}
    if y >= 0:
        return {"applied_N": y, "lift_N": 0.0}
    return {"applied_N": 0.0, "lift_N": y}


def discharge_cell(cell, current_A, dt, cutoff_v=3.1):
    """Advance one cell: soc-tracked OCV with a cutoff floor."""
    cell = dict(cell)
    cap_ah = max(1e-9, float(cell.get("cell_ah", 1.3)))
    cell["used_ah"] = float(cell.get("used_ah", 0.0)) + float(current_A) * dt / 3600.0
    soc = max(0.0, 1.0 - cell["used_ah"] / cap_ah)
    cell["soc"] = soc
    flat_v = float(cell.get("flat_v", 3.0))
    full_v = float(cell.get("full_v", 4.2))
    cutoff = float(cell.get("cutoff_v", cutoff_v))
    cell["voltage"] = max(cutoff, flat_v + soc * (full_v - flat_v))
    return cell


def discharge_step(pack, motor_currents_A, dt):
    """Discharge the pack by ``dt`` split into 4 sub-calls of dt/4.

    Total drawn current sums all motors; equals 4x discharge_cell(dt/4).
    """
    pack = dict(pack)
    if not pack.get("emulate", True):
        return pack
    total = float(sum(motor_currents_A))
    sub = [total / 4.0] * 4
    cell = {"cell_ah": pack.get("cell_ah", 1.3),
            "used_ah": pack.get("used_ah", 0.0),
            "soc": pack.get("soc", 1.0),
            "flat_v": pack.get("flat_v", 3.0),
            "full_v": pack.get("full_v", 4.2),
            "cutoff_v": pack.get("cutoff_v", 3.1)}
    for current in sub:
        cell = discharge_cell(cell, current, dt / 4.0)
    pack.update({k: cell[k] for k in ("used_ah", "soc")})
    cells = int(pack.get("cells", 4))
    pack["voltage"] = cells * cell["voltage"]
    return pack


def recharge_pack(pack, charge_ah, dt_seconds):
    """Capacity-clamped recharge placeholder (Propulsion.cs BatteryPack.Recharge).

    Mirrors the C# semantics exactly: non-positive inputs are a no-op; the
    charge rate is converted to Ah, clamped to spare pack capacity, then
    ``used_ah`` is decremented and ``soc`` topped up (clamped to 1.0). Like
    the C#, voltage is NOT recomputed here; it refreshes on the next
    ``discharge_step`` call.
    """
    pack = dict(pack)
    if float(charge_ah) <= 0.0 or float(dt_seconds) <= 0.0:
        return pack
    cell_ah = float(pack.get("cell_ah", 1.3))
    cells = int(pack.get("cells", 4))
    cups = max(1e-9, cell_ah * cells)
    soc = float(pack.get("soc", 1.0))
    spare_ah = cups * (1.0 - soc)
    add_ah = min(float(charge_ah) * float(dt_seconds) / 3600.0, spare_ah)
    pack["used_ah"] = max(0.0, float(pack.get("used_ah", 0.0)) - add_ah)
    pack["soc"] = min(1.0, soc + add_ah / cups)
    return pack
