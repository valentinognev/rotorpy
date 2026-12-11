"""Velocidrone frame aerodynamics (parasitic drag + frame lift).

Standalone from propulsion: frame drag is independent of per-prop state.
``step_drag`` follows the new-drag code path by default; the legacy
per-axis quadratic path is kept behind ``use_new_drag=False``.

Body-frame sign conventions: lift is +z, wind is added to the velocity.
"""

import numpy as np

AOS55_FRAME = {
    "xarea": 0.52, "yarea": 0.87, "zarea": 0.3,
    "drag_coef": 0.014, "expo_drag": 0.005, "expo_decay": 15.0,
    "lift_coef": 0.0036, "static_drag": 0.0,
}

RHO = 1.225


def _aero_params(d):
    base = dict(AOS55_FRAME)
    if d:
        base.update(d)
    return base


def step_drag(d, v_body, thrust_sum_N, speed_ms=None, wind_body=None,
              use_new_drag=True, ducted=False, duct_factor=1.0, duct_fade=1.0,
              old_drag=False, old_drag_static_coef=0.014):
    """Frame drag + lift in the body frame.

    Returns dict(force_body_N(3,), lift_body_N(3,), effective_area).
    Drag is capped at 5% of ``thrust_sum_N``; below 3 m/s the static
    linear branch applies. Lift ports RigidBodyDynamics.cs:143-159
    (InducedLift above 3 m/s along -up (FLU -z) at the COM (zero torque).
    The fcl.dat-table overallLift term (LiftScale :161-173,
    ``c * fclTable[i * 10]``, ``i = min(floor(|oa_deg|), 89)``) is an explicit
    TODO until fcl.dat is recovered; no table values exist in repo or ref.
    """
    p = _aero_params(d)
    v_body = np.asarray(v_body, dtype=float).reshape(3)
    if wind_body is not None:
        v_body = v_body + np.asarray(wind_body, dtype=float).reshape(3)
    speed = float(np.linalg.norm(v_body)) if speed_ms is None else float(speed_ms)

    areas = np.array([p["xarea"], p["yarea"], p["zarea"]], dtype=float)
    a_eff = float(np.dot(areas, np.abs(v_body) / speed)) if speed > 1e-9 else 0.0
    if ducted:
        # RigidBodyDynamics.cs:119-124: f = 1 + (ductFactor - 1) * (1 - clamp01(mag / ductFade));
        # px *= f; pz *= f (Unity x/z only, y untouched). Unity X (right) -> FLU Y,
        # Unity Z (fwd) -> FLU X, so the fade scales FLU areas[0] and areas[1].
        fade = 1.0 if duct_fade <= 0 else 1.0 - min(1.0, max(0.0, speed / duct_fade))
        f = 1.0 + (float(duct_factor) - 1.0) * fade
        areas = np.array([areas[0] * f, areas[1] * f, areas[2]], dtype=float)
        a_eff = float(np.dot(areas, np.abs(v_body) / speed)) if speed > 1e-9 else 0.0
    if speed < 3.0 and p["static_drag"] > 0:
        force = -p["static_drag"] * v_body
    elif old_drag:
        # RigidBodyDynamics.cs:134-141 OldDrag legacy path (scalar tarea blend):
        # k = -|mag| * mag * tarea * staticCoef (staticCoef = frameLiftCoef 0.014).
        # Distinct from the Drag1 per-axis path below (:99-108), which stays
        # behind use_new_drag=False for backward compatibility.
        k = -abs(speed) * speed * a_eff * float(old_drag_static_coef)
        force = k * (v_body / speed) if speed > 1e-9 else np.zeros(3)
    elif use_new_drag:
        q = 0.5 * RHO * speed
        # RigidBodyDynamics.cs:127-129: t = clamp01(mag / expoDecay),
        # s = t*t*(3 - 2*t) (SmoothStep), coef = dragCoef + expoDrag * (1 - s).
        # NOTE: the 0.5*RHO q-form is kept deliberately: the exact C# form
        # k = -mag^2 * coef * effArea has no density factor, and switching to
        # it rescales AOS55 drag ~1.6x against which drag_coef 0.014 was tuned.
        decay = float(p["expo_decay"])
        t = 1.0 if decay <= 0 else min(1.0, max(0.0, speed / decay))
        s = t * t * (3.0 - 2.0 * t)
        coef = p["drag_coef"] + p["expo_drag"] * (1.0 - s)
        mag = q * a_eff * coef * speed
        force = -mag * (v_body / speed) if speed > 1e-9 else np.zeros(3)
    else:
        # Drag1Force :99-108 per-axis quadratic (legacy, kept for compat).
        force = -areas * p["drag_coef"] * speed * v_body

    cap = 0.05 * abs(float(thrust_sum_N))
    nrm = float(np.linalg.norm(force))
    if cap > 0 and nrm > cap:
        force = force * (cap / nrm)

    t_sum = float(thrust_sum_N)
    if speed < 3.0:
        # InducedStatic port: induced vector replaced by vel * -staticCoef.
        lift = -p["static_drag"] * v_body
    else:
        # InducedLift port: b = 0.05 * T, capped by 0.05 * T^2 / speed^2,
        # applied along -up (FLU -z) at the COM (zero torque).
        b = 0.05 * t_sum
        if speed <= 0.5:
            lift_mag = b
        else:
            lift_mag = min(b, 0.05 * t_sum * t_sum / (speed * speed))
        lift = np.array([0.0, 0.0, -lift_mag])
    return {"force_body_N": force, "lift_body_N": lift,
            "effective_area": float(a_eff if speed > 1e-9 else 0.0)}
