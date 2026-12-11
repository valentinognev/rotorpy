"""Betaflight gain defaults for the Velocidrone AOS 5.5 port.

PID values are Betaflight 4.x-style defaults; measured Velocidrone
pidProfile values were unrecoverable (obfuscated keys in the decompile)
and remain an upstream gap.
"""

GYRO_TIME_CONSTANT = 60.0

MOTOR_MIN_US = 1000.0
MOTOR_MAX_US = 2000.0
MIN_THROTTLE_US = 1040.0

AIRMODE = True

ITERM_LIMIT = 400.0

# {axis: (P, I, D, F)} Betaflight 4.x-style defaults.
PID_GAINS = {
    "roll": (40.0, 75.0, 30.0, 65.0),
    "pitch": (40.0, 75.0, 30.0, 65.0),
    "yaw": (45.0, 80.0, 0.0, 65.0),
}

# Outer-loop gains for the flat-output (hover) fallback path.
OUTER_GAINS = {"kp_pos": 2.0, "kd_pos": 1.0, "kp_att": 8.0, "kd_att": 1.5}
