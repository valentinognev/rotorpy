"""VelocidroneMultirotor: Multirotor subclass wiring the VD aero/propulsion.

Wiring (single home for each VD model):
  * params: :func:`velocidrone_quad_params` (superset of hummingbird keys).
  * frame aero: :func:`step_drag` replaces the base quadratic parasitic drag
    (base ``c_Dx/y/z`` are zeroed on a private copy to avoid double counting).
  * propulsion: :func:`step_prop` per-prop states are held on the vehicle
    (``prop_states``/``pack_state``) and advanced with :meth:`step_props`.
    :meth:`step` advances the blade-element states once per Environment step
    (throttles mapped from commanded speeds) so normal Environment runs
    evolve PropWash/VrsInflow/WashAlign/Omega per PropAero.cs:398-549; the
    base first-order motor lag (``tau_m``) still integrates the shaft speeds.
    The drag cap uses summed blade-element thrust, falling back to the
    ``k_eta`` seed only before the first :meth:`step_props` advance.

``set_frame()`` is inherited from :class:`Multirotor` (FLU-ENU default,
FRD-NED supported, idempotent).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.velocidrone_aero import step_drag
from rotorpy.vehicles.velocidrone_params import velocidrone_quad_params
from rotorpy.vehicles.velocidrone_propulsion import (
    discharge_step,
    make_pack_state,
    make_prop_state,
    step_prop,
)


class VelocidroneMultirotor(Multirotor):
    """Multirotor with Velocidrone AOS 5.5 frame aero + propulsion hooks."""

    def __init__(self, quad_params=None, use_vd_aero=True, vd_gravity=None, **kwargs):
        if quad_params is None:
            quad_params = velocidrone_quad_params()
        params = dict(quad_params)
        # Base quadratic parasitic drag would double-count step_drag.
        params["c_Dx"] = 0.0
        params["c_Dy"] = 0.0
        params["c_Dz"] = 0.0
        super().__init__(params, **kwargs)
        if vd_gravity is not None:
            # Dynamics.cs:29-30 BF branch: Physics.gravity = (0,-9.8,0)*1.1
            # = -10.78 m/s^2, a non-physical 10% scaler. Default (None) keeps
            # 9.81 so hover thrust stays consistent with the IMU gravity
            # vector, controllers, and estimators. Pass vd_gravity=10.78 only
            # to reproduce Velocidrone BF-branch heaviness. set_frame()
            # rebuilds weight from self.g, so this stays frame-safe.
            self.g = float(vd_gravity)
            self.weight = np.array([0.0, 0.0, -self.mass * self.g])
        self.vd_params = quad_params
        self.use_vd_aero = use_vd_aero
        vd_prop = quad_params.get("vd_prop", {})
        vd_motor = quad_params.get("vd_motor", {})
        vd_esc = quad_params.get("vd_esc", {})
        vd_batt = quad_params.get("vd_batt", {})
        self.vd_chain = {"p": vd_prop, "m": vd_motor, "esc": vd_esc}
        self.prop_states = [make_prop_state() for _ in range(self.num_rotors)]
        self._vd_stepped = False
        _em = vd_batt.get("emulate", True)
        if isinstance(_em, str):
            _em = _em.strip().lower() not in ("no", "false", "0", "off", "n")
        self.pack_state = make_pack_state(
            cells=int(vd_batt.get("cells", 4)),
            voltage=float(vd_batt.get("voltage", 14.8)),
            cell_ah=float(vd_batt.get("cell_ah", 1.3)),
            cell_r=float(vd_batt.get("cell_r", 0.003)),
            emulate=bool(_em))

    def step_props(self, throttles, dt, bodies=None):
        """Advance each per-prop state; returns list of step_prop dicts."""
        self._vd_stepped = True
        out = []
        for i, thr in enumerate(throttles):
            body = bodies[i] if bodies else {}
            out.append(step_prop(self.vd_chain["p"], self.vd_chain["m"],
                                 self.vd_chain["esc"], self.pack_state,
                                 float(thr), dt, body,
                                 state=self.prop_states[i]))
        return out

    def _vd_thrust_sum(self, rotor_speeds):
        """Blade-element thrust sum for the drag cap (c+e contract fix).

        Uses summed ``step_prop`` thrust once the per-prop states have been
        advanced; falls back to the ``k_eta`` hover-fit seed before that
        (documented seed-only role per velocidrone_params).
        """
        be = float(sum(float(s.get("thrust", 0.0)) for s in self.prop_states))
        if be > 0.0:
            return be
        return float(np.sum(self.k_eta * np.asarray(rotor_speeds, dtype=float) ** 2))

    def compute_body_wrench(self, body_rates, rotor_speeds, body_airspeed_vector):
        FtotB, MtotB = super().compute_body_wrench(
            body_rates, rotor_speeds, body_airspeed_vector)
        if self.use_vd_aero and self.aero:
            vd = step_drag(self.vd_params.get("vd_frame"),
                           np.asarray(body_airspeed_vector, dtype=float),
                           self._vd_thrust_sum(rotor_speeds))
            FtotB = FtotB + vd["force_body_N"] + vd["lift_body_N"]
        if self._vd_propulsion_ready():
            FtotB, MtotB = self._apply_vd_propulsion(FtotB, MtotB, rotor_speeds)
        return (FtotB, MtotB)

    def _vd_propulsion_ready(self):
        """True once step_props has advanced the blade-element states."""
        return bool(self.use_vd_aero) and bool(self._vd_stepped) and all(
            "motor_torque_Nm" in s for s in self.prop_states)

    def _apply_vd_propulsion(self, FtotB, MtotB, rotor_speeds):
        """Replace seed thrust/yaw with PropApply terms (RigidBodyDynamics.cs:71-97).

        The super() wrench uses hover-fit seeds (k_eta/k_m); the VD chain
        overrides both: per-prop applied thrust at the hub (r x F gives the
        roll/pitch moments), reaction torques motorTorque*TorqueScale about
        the thrust axis (replacing, not adding to, seed M_yaw), and summed
        withheld negLift re-applied at the COM (zero moment). Seed H/M_flap/
        k_h/D terms are zero under VD params, so only seed T and M_yaw are
        subtracted. Deform factor is 1.0 (no PropAero.cs consumer); trim 0.0
        (live value unresolved, :66-70).
        """
        from rotorpy.vehicles.multirotor import Multirotor
        from rotorpy.vehicles.velocidrone_propulsion import (
            apply_prop, prop_reaction_Nm)
        speeds = np.asarray(rotor_speeds, dtype=float)
        seed_T = self.k_eta * speeds ** 2
        Tseed = self.thrust_axis[:, None] * seed_T[None, :]
        M_force_seed = -np.einsum(
            'ijk, ik->j', Multirotor.hat_map(self.rotor_geometry), Tseed)
        M_yaw_seed = self.thrust_axis * float(
            np.sum(self.k_m * speeds ** 2 * np.asarray(self.rotor_dir)))
        enable_3d = bool(self.vd_chain["esc"].get("enable_3d", False))
        applied, neg_sum = [], 0.0
        react = np.zeros(3)
        for i, s in enumerate(self.prop_states):
            ap = apply_prop(float(s.get("thrust", 0.0)), enable_3d=enable_3d)
            neg_sum += ap["lift_N"]
            applied.append(ap["applied_N"])
            react = react + self.thrust_axis * prop_reaction_Nm(
                float(s.get("motor_torque_Nm", 0.0)),
                spin_sign=float(np.asarray(self.rotor_dir)[i]),
                omega=float(s.get("Omega", 0.0)), enable_3d=enable_3d)
        applied = np.asarray(applied, dtype=float)
        Tvd = self.thrust_axis[:, None] * applied[None, :]
        M_force_vd = -np.einsum(
            'ijk, ik->j', Multirotor.hat_map(self.rotor_geometry), Tvd)
        FtotB = (FtotB - self.thrust_axis * float(np.sum(seed_T))
                 + self.thrust_axis * (float(np.sum(applied)) + float(neg_sum)))
        MtotB = MtotB - M_force_seed - M_yaw_seed + M_force_vd + react
        return (FtotB, MtotB)

    def step(self, state, control, t_step):
        """Advance blade-element propulsion, then integrate base dynamics.

        Maps commanded rotor speeds to 0..1 throttles (inverse of the
        controller's fractions-to-speeds) and bodies (up-positive axial,
        lateral magnitude) so one :meth:`step_props` call per Environment
        step keeps PropWash/VrsInflow/WashAlign/Omega evolving on the normal
        ``Environment`` path; the base ``tau_m`` lag still integrates speeds.
        """
        cmd = np.clip(
            np.asarray(self.get_cmd_motor_speeds(state, control), dtype=float),
            self.rotor_speed_min, self.rotor_speed_max)
        span = self.rotor_speed_max - self.rotor_speed_min
        if span > 0:
            throttles = np.clip((cmd - self.rotor_speed_min) / span, 0.0, 1.0)
        else:
            throttles = np.zeros_like(cmd)
        rot = Rotation.from_quat(np.asarray(state["q"], dtype=float))
        v_body = rot.as_matrix().T @ (
            np.asarray(state["v"], dtype=float) - np.asarray(state["wind"], dtype=float))
        bodies = [{"v_axial": float(v_body[2]),
                   "v_horiz": float(np.hypot(v_body[0], v_body[1]))}
                  for _ in range(self.num_rotors)]
        results = self.step_props(throttles, float(t_step), bodies)
        self.pack_state = discharge_step(
            self.pack_state,
            [float(r.get("current_A", 0.0)) for r in results],
            float(t_step))
        return super().step(state, control, t_step)
