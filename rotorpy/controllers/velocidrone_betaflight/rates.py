"""Betaflight rate mapping (actual rates / Betaflight expo curve)."""

import numpy as np

RATE_DEFAULTS = {
    "roll": {"rc_rate": 1.0, "rc_expo": 0.0, "super_rate": 0.7},
    "pitch": {"rc_rate": 1.0, "rc_expo": 0.0, "super_rate": 0.7},
    "yaw": {"rc_rate": 1.0, "rc_expo": 0.0, "super_rate": 0.7},
}


def rc_to_stick(rc_1000_2000):
    """RC pulse (1000..2000us) to stick deflection (-1..1)."""
    rc = np.asarray(rc_1000_2000, dtype=float)
    return np.clip((rc - 1500.0) / 500.0, -1.0, 1.0)


def _axis_rate(stick, rc_rate, rc_expo, super_rate):
    # Expo soften around center, rcRate break, super-rate factor.
    expo = stick * (1.0 - rc_expo) + stick ** 3 * rc_expo
    base = expo * rc_rate * 200.0  # deg/s scale
    factor = 1.0 / max(1e-6, 1.0 - abs(stick) * super_rate)
    return base * (1.0 + super_rate * (factor - 1.0) / 3.0)


def apply_betaflight_rates(rc_1000_2000, rates=None):
    """Map 4ch RC (roll, pitch, yaw, throttle) to rate setpoints (deg/s)."""
    rates = rates or RATE_DEFAULTS
    stick = rc_to_stick(rc_1000_2000)
    out = np.zeros(3)
    for i, axis in enumerate(("roll", "pitch", "yaw")):
        r = rates[axis]
        out[i] = _axis_rate(stick[i], r["rc_rate"], r["rc_expo"], r["super_rate"])
    return out
