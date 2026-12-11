"""Velocidrone wind profile (port of ref/Source/reconstructed/src/WindModel.cs + Wind.cs).

Live-path port of Velocidrone ``WindState`` (V18) with the ``WindField``
log-profile shape (V28/F0). Provides the reference log profile, the
15-entry gust tables, and ``GetWind(h, t)`` behind the standard RotorPy
``update(t, position)`` template interface.

Ground truth:
  * Log profile: ``Profile(h) = FricSpeed / Kappa * ln((h - Ground) / Roughness)``,
    0 unless ``(h - Ground) / Roughness > 1`` (WindModel.cs:95-99;
    Wind.cs WindField.SpeedAt:38-53).
  * Gust update loop (WindModel.cs:72-90) with Start tables
    (WindModel.cs:28-37). Loop reads indices 0..13; index 14 is stored but
    never read (observed quirk, preserved).
  * ``GetWind(h, t)`` (WindModel.cs:104-115): disabled flag returns the stale
    cached vector ``(CachedX, 0, CachedZ)`` (zero unless previously enabled
    with nonzero speed). Note: the F0 ``WindField.GetWind`` variant instead
    returns exact zero when disabled (Wind.cs:38-43); the still-air polarity
    is unresolved there, so this class follows the live ``WindState`` path.
  * ``SetFromRow`` (WindModel.cs:56-69): ``TurbAmp = 0.3 * turbulence``,
    ``FricSpeed = speed * Kappa / ln(10 / roughness)``. Column mapping is
    positional/inferred; both angle columns hold 0.0 in every shipped
    ``wind_state`` row so the mapping is numerically moot.

Sign-convention note (must read before wiring drag directly):
  RotorPy airspeed is ``v - w`` (``multirotor.py:418``,
  ``velocidrone_multirotor.py:110-111``): the simulator sets
  ``state['wind'] = wind_profile.update(t, x)`` and subtracts it.
  Velocidrone drag injection is ``v + w`` (``Wind.cs DragInjection``,
  ``velocidrone_aero.py:42`` ``v_body = v_body + wind_body``).
  ``VelocidroneMultirotor.compute_body_wrench`` already subtracts at the
  state level and calls ``step_drag`` without ``wind_body``, so return the VD
  vector unchanged from ``update()``. Only when calling ``step_drag`` with an
  *inertial* body velocity plus a separate wind should you use
  ``EffectiveVelocity(v, w) = v + w`` (documented helper below).

Frame note: Velocidrone ``WindSample`` is ``(X, 0, Z)`` (Unity Y-up, vertical
component always zero). This port maps VD X -> world x, VD Z -> world y,
vertical -> 0, and takes height ``h = position[2]`` (ENU altitude).
"""

import math
import numpy as np


class VelocidroneWind(object):
    """Velocidrone log-profile + gust wind. Template-compatible wind object."""

    KAPPA = 0.41
    DEG_DIVISOR = 57.296
    TURB_SCALE = 0.3
    FREQ_GAIN = 10.0
    TWO_PI_OVER_60 = math.pi * 2.0 / 60.0

    # Gust tables from WindManager Start. Index 14 never read.
    GUST_FREQ = np.array(
        [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6,
         6.8, 8.2, 10.0, 12.0, 15.0],
        dtype=float,
    )
    GUST_AMP = np.array(
        [0.20, 0.30, 0.50, 0.70, 0.95, 0.95, 0.70, 0.50, 0.30, 0.20,
         0.15, 0.12, 0.11, 0.09, 0.08],
        dtype=float,
    )
    N_GUST = 14  # gust loop runs i < 14; GUST_*[14] stored, unread.

    def __init__(self, speed=0.0, ground=0.0, base_angle=0.0, turbulence=0.0,
                 direction=0.0, roughness=0.1, frequency=1.0, enabled=True,
                 phase_a=0.0, phase_b=0.0):
        """Inputs (mirrors WindState.SetFromRow + deterministic phases):
        speed := reference wind speed (m/s); 0 disables profile output.
        ground := ground height offset (m); height is (h - ground).
        base_angle, direction := degrees; projection uses (BaseAngle-Direction).
        turbulence := scales TurbAmp = 0.3 * turbulence.
        roughness := log-profile roughness (> 0; shipped value 0.1).
        frequency := gust time-scale multiplier (GetWind scales t by
            frequency * 10 before GustUpdate).
        enabled := still-air flag; False returns stale cached vector.
        phase_a, phase_b := deterministic gust phases (replace Unity Random).
        """
        self.enabled = bool(enabled)
        self.phase_a = float(phase_a)
        self.phase_b = float(phase_b)
        self.set_from_row(speed, ground, base_angle, turbulence,
                          direction, roughness, frequency, enabled)
        self.gust_x = 0.0
        self.gust_z = 0.0
        self.cached_x = 0.0
        self.cached_z = 0.0
        self.last_t = 0.0

    def set_from_row(self, speed, ground, base_angle, turbulence,
                     direction, roughness, frequency, enabled=True):
        """Live SetWind positional port."""
        self.enabled = bool(enabled)
        self.speed = float(speed)
        self.base_angle = float(base_angle)
        self.turb_amp = self.TURB_SCALE * float(turbulence)
        self.ground = float(ground)
        self.direction = float(direction)
        self.roughness = float(roughness)
        self.freq_mult = float(frequency)
        if self.roughness > 0.0:
            self.fric_speed = (self.speed * self.KAPPA
                               / math.log(10.0 / self.roughness))
        else:
            self.fric_speed = 0.0

    def speed_at(self, h):
        """Log-profile core (WindModel.Profile + WindField.SpeedAt shape)."""
        if self.speed <= 0.0:
            return 0.0
        if self.roughness <= 0.0:
            return 0.0
        r = (float(h) - self.ground) / self.roughness
        if not r > 1.0:
            return 0.0
        return self.fric_speed / self.KAPPA * math.log(r)

    # Alias for the Wind.cs WindField vocabulary.
    SpeedAt = speed_at

    def gust_update(self, t):
        """Live gust update."""
        if abs(float(t) - self.last_t) > 0.01:
            self.last_t = float(t)
            gx, gz = 0.0, 0.0
            for i in range(self.N_GUST):
                f = ((t - self.phase_a) * self.GUST_FREQ[i]
                     * self.TWO_PI_OVER_60)
                f2 = ((t - self.phase_b) * self.GUST_FREQ[i]
                      * self.TWO_PI_OVER_60)
                gx += self.GUST_AMP[i] * math.sin(f)
                gz += self.GUST_AMP[i] * math.sin(f2)
            gz = 0.5 * gz * self.turb_amp
            gx = gx * self.turb_amp
            self.gust_x = gx + 1.0
            self.gust_z = gz

    def get_wind(self, h, t):
        """Live GetWind. Returns (x, y=0, z) VD-frame vector."""
        if not self.enabled:
            return np.array([self.cached_x, 0.0, self.cached_z])
        self.gust_update(float(t) * self.freq_mult * self.FREQ_GAIN)
        prof = self.speed_at(h)
        cos_a = 0.0 - math.cos((self.base_angle - self.direction)
                               / self.DEG_DIVISOR)
        sin_a = 0.0 - math.sin((self.base_angle - self.direction)
                               / self.DEG_DIVISOR)
        cos_b = 0.0 - math.cos((90.0 + self.base_angle - self.direction)
                               / self.DEG_DIVISOR)
        sin_b = 0.0 - math.sin((90.0 + self.base_angle - self.direction)
                               / self.DEG_DIVISOR)
        self.cached_x = prof * (self.gust_x * cos_a + self.gust_z * cos_b)
        self.cached_z = prof * (self.gust_x * sin_a + self.gust_z * sin_b)
        return np.array([self.cached_x, 0.0, self.cached_z])

    # Alias for the WindState vocabulary.
    GetWind = get_wind

    @staticmethod
    def effective_velocity(v, w):
        """Velocidrone DragInjection port: v + w.

        Use ONLY when calling ``step_drag`` (or another VD drag path) with an
        inertial body velocity and a separate wind vector. Do NOT add before
        storing into ``state['wind']``: RotorPy dynamics already compute
        airspeed as ``v - w``.
        """
        return (np.asarray(v, dtype=float).reshape(3)
                + np.asarray(w, dtype=float).reshape(3))

    def current_wind(self):
        """getCurrentWind: magnitude of the cached vector."""
        return float(math.sqrt(self.cached_x ** 2 + self.cached_z ** 2))

    def update(self, t, position):
        """Template interface: world-frame wind at time t and position.

        Height is ``position[2]`` (ENU altitude); VD ``(X, 0, Z)`` maps to
        world ``(x=X, y=Z, z=0)``.
        """
        h = float(np.asarray(position, dtype=float).reshape(-1)[2])
        vd = self.get_wind(h, float(t))
        return np.array([vd[0], vd[2], 0.0])
