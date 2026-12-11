"""Velocidrone Betaflight controller: gyro -> PID -> quad-X mixer -> ESC."""

import math

import numpy as np

from rotorpy.controllers.velocidrone_betaflight import gains
from rotorpy.controllers.velocidrone_betaflight.rates import (
    apply_betaflight_rates,
    rc_to_stick,
)

_AXES = ("roll", "pitch", "yaw")


def gyro_to_betaflight(gyro_flu, dt, time_constant=gains.GYRO_TIME_CONSTANT,
                       _state=None):
    """Remap FLU gyro body rates with a stateful first-order lowpass.

    Ports RigidBodyDynamics.cs:25-32 GyroFiltered (in-place exponential
    low-pass, alpha = dt * timeConst, no clamp): out =
    (1 - alpha) * prev + alpha * mapped, mapped = [x, -y, -z].
    Pass the controller's ``_gyro_state`` as ``_state`` (or reuse the
    returned vector) so the filter persists across calls; ``None`` starts
    from zero.
    """
    gyro_flu = np.asarray(gyro_flu, dtype=float).reshape(3)
    alpha = float(dt) * float(time_constant)
    mapped = np.array([gyro_flu[0], -gyro_flu[1], -gyro_flu[2]])
    prev = np.zeros(3) if _state is None else np.asarray(_state, dtype=float).reshape(3)
    return (1.0 - alpha) * prev + alpha * mapped


def _esc_lut_lookup(table, x):
    """EscCurve.cs:10-27 Lookup port: NaN -> 0, idx = floor(|x| * 999)."""
    t = np.asarray(table, dtype=float)
    v = float(x)
    if math.isnan(v):
        return 0.0
    idx = int(math.floor(abs(v) * 999.0))
    idx = max(0, min(999, idx))
    idx = min(idx, len(t) - 1)  # short-table guard; 1000+ tables match C# exactly
    sign = -1.0 if v < 0.0 else 1.0
    return float(np.clip(sign * t[idx], 0.0, 1.0))


class VelocidroneBetaflight:
    """Betaflight-style rate controller driving Multirotor motor speeds."""

    def __init__(self, vehicle_params, pid_gains=None, rate_profile=None,
                 esc_curve=None):
        self.params = vehicle_params
        self.pid_gains = dict(pid_gains) if pid_gains else dict(gains.PID_GAINS)
        self.rate_profile = rate_profile or {}
        # esc_curve: None (linear identity placeholder), callable, or
        # 1000-entry lookup table mapping throttle fraction -> fraction.
        self.esc_curve = esc_curve
        self._iterm = np.zeros(3)
        self._prev_gyro = np.zeros(3)
        self._gyro_state = np.zeros(3)
        mass = float(vehicle_params.get("mass", 0.5))
        k_eta = float(vehicle_params.get("k_eta", 5.57e-06))
        w_min = float(vehicle_params.get("rotor_speed_min", 0.0))
        w_max = float(vehicle_params.get("rotor_speed_max", 1500.0))
        w_hover = float(np.sqrt(mass * 9.81 / (4.0 * k_eta)))
        self.hover_fraction = float(np.clip(
            (w_hover - w_min) / max(1e-9, w_max - w_min), 0.0, 0.95))

    # -- PID core: P/I on setpoint-gyro error with clamping, D on measurement.
    def pid_step(self, setpoint_dps, gyro_dps, dt):
        setpoint_dps = np.asarray(setpoint_dps, dtype=float).reshape(3)
        gyro_dps = np.asarray(gyro_dps, dtype=float).reshape(3)
        err = setpoint_dps - gyro_dps
        self._iterm = np.clip(self._iterm + err * dt,
                              -gains.ITERM_LIMIT, gains.ITERM_LIMIT)
        d_meas = (gyro_dps - self._prev_gyro) / max(dt, 1e-6)
        self._prev_gyro = gyro_dps.copy()
        out = np.zeros(3)
        for i, axis in enumerate(_AXES):
            p, ig, d, f = self.pid_gains[axis]
            out[i] = p * err[i] + ig * self._iterm[i] - d * d_meas[i] + f * setpoint_dps[i] / 1000.0
        return out

    # -- Quad-X mixer to 1000..2000us with armed floor.
    def mixer_to_motor_us(self, throttle_frac, pid_out):
        base = gains.MOTOR_MIN_US + float(throttle_frac) * (
            gains.MOTOR_MAX_US - gains.MOTOR_MIN_US)
        mix = np.array([pid_out[0] + pid_out[1] - pid_out[2],
                        -(pid_out[0] - pid_out[1] - pid_out[2]),
                        -(pid_out[0] + pid_out[1] + pid_out[2]),
                        pid_out[0] - pid_out[1] + pid_out[2]])
        scale = 0.02 * (gains.MOTOR_MAX_US - gains.MOTOR_MIN_US) / 500.0
        us = base + mix * scale
        floor = gains.MIN_THROTTLE_US if gains.AIRMODE else gains.MOTOR_MIN_US
        return np.clip(us, floor, gains.MOTOR_MAX_US)

    def esc_motor_map(self, motor_us):
        # esc_curve: None (linear identity placeholder; the DB selects
        # esc-profile-5inch.dat but the .dat is not shipped), callable, or
        # lookup table (1000-entry floor(|x| * 999) semantics per EscCurve).
        frac = (np.asarray(motor_us, dtype=float) - gains.MOTOR_MIN_US) / (
            gains.MOTOR_MAX_US - gains.MOTOR_MIN_US)
        frac = np.clip(frac, 0.0, 1.0)
        if callable(self.esc_curve):
            frac = np.clip([self.esc_curve(f) for f in frac], 0.0, 1.0)
        elif self.esc_curve is not None:
            table = self.esc_curve
            frac = np.clip([_esc_lut_lookup(table, f) for f in frac], 0.0, 1.0)
        return frac

    def fractions_to_speeds(self, frac):
        p = self.params
        w_min, w_max = float(p["rotor_speed_min"]), float(p["rotor_speed_max"])
        return w_min + np.asarray(frac, dtype=float) * (w_max - w_min)

    def update(self, t, state, flat_output):
        """Compute control inputs; returns all 8 Multirotor abstraction keys.

        Accepts flat_output as rc_1000_2000 (4ch), rate+throttle
        (cmd_rates_dps/cmd_throttle), or flat-output hover dict (x/.../yaw).
        Primary output is cmd_motor_speeds (rad/s).
        """
        dt = float(flat_output.get("dt", 0.002))
        self._gyro_state = gyro_to_betaflight(
            state["w"], dt, gains.GYRO_TIME_CONSTANT, self._gyro_state)
        gyro_dps = self._gyro_state * 57.29578
        if "rc_1000_2000" in flat_output:
            rc = np.asarray(flat_output["rc_1000_2000"], dtype=float)
            setpoint = apply_betaflight_rates(rc, self.rate_profile or None)
            throttle = float(np.clip((rc[3] - 1000.0) / 1000.0, 0.0, 1.0))
        elif "cmd_rates_dps" in flat_output:
            setpoint = np.asarray(flat_output["cmd_rates_dps"], dtype=float)
            throttle = float(flat_output.get("cmd_throttle", self.hover_fraction))
        else:
            # Minimal geometric fallback: hover with yaw from flat output.
            setpoint = np.zeros(3)
            throttle = self.hover_fraction
        pid = self.pid_step(setpoint, gyro_dps, dt)
        us = self.mixer_to_motor_us(throttle, pid)
        frac = self.esc_motor_map(us)
        speeds = self.fractions_to_speeds(frac)
        k_eta = float(self.params.get("k_eta", 5.57e-06))
        thrust = float(np.sum(k_eta * speeds ** 2))
        return {
            "cmd_motor_speeds": speeds,
            "cmd_motor_thrusts": float(self.params.get("k_eta", 5.57e-06)) * speeds ** 2,
            "cmd_thrust": thrust,
            "cmd_moment": np.zeros(3),
            "cmd_w": np.deg2rad(setpoint),
            "cmd_q": np.array([0, 0, 0, 1.0]),
            "cmd_v": np.zeros(3),
            "cmd_acc": np.array([0, 0, 9.81]),
        }
