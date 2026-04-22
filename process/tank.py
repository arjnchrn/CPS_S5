"""
Tank Process Model — Single-tank CPS physical process.

Dynamics:
    dh/dt = (q_in - q_out) / A
    q_out = Cv * valve_pos * sqrt(max(h, 0))

Safety envelope: [H_SAFE_MIN, H_SAFE_MAX]
Physical bounds:  [0, H_MAX]
"""

import numpy as np


# ── Physical constants ────────────────────────────────────────────────────────
AREA        = 2.0   # Cross-sectional area (m²)
CV          = 0.6   # Valve flow coefficient (m^2.5/s)
H_MAX       = 10.0  # Tank height (m)
H_MIN       = 0.0
H_SAFE_MAX  = 8.0   # Upper safety limit
H_SAFE_MIN  = 2.0   # Lower safety limit
H_NOMINAL   = 5.0   # Desired operating point

Q_IN_MIN    = 0.2   # Minimum inflow (m³/s)
Q_IN_MAX    = 0.9   # Maximum inflow
Q_IN_NOM    = 0.5   # Nominal inflow


class TankProcess:
    """
    Simulates a single liquid-storage tank with:
      - Configurable inflow (disturbance input)
      - Outlet valve position (controller output)
      - Level as the observed state variable
    """

    def __init__(self, initial_level: float = H_NOMINAL, initial_q_in: float = Q_IN_NOM):
        self.A             = AREA
        self.Cv            = CV
        self.H_max         = H_MAX
        self.H_safe_max    = H_SAFE_MAX
        self.H_safe_min    = H_SAFE_MIN

        self.level         = float(initial_level)
        self.q_in          = float(initial_q_in)   # Externally set disturbance
        self.outlet_valve  = 0.5                    # Set by controller [0, 1]

        # Disturbance model state
        self._disturbance_timer = 0.0
        self._next_disturbance  = 30.0

    # ── Core physics ─────────────────────────────────────────────────────────

    def outflow(self) -> float:
        return self.Cv * self.outlet_valve * np.sqrt(max(self.level, 0.0))

    def step(self, dt: float) -> float:
        """Advance simulation by dt seconds. Returns new level."""
        q_out   = self.outflow()
        dh_dt   = (self.q_in - q_out) / self.A
        self.level = float(np.clip(self.level + dh_dt * dt, self.H_min, self.H_max))
        self._tick_disturbance(dt)
        return self.level

    # ── Disturbance injection ─────────────────────────────────────────────────

    def _tick_disturbance(self, dt: float):
        """Random inflow disturbances to keep the process interesting."""
        self._disturbance_timer += dt
        if self._disturbance_timer >= self._next_disturbance:
            self.q_in = float(np.clip(
                self.q_in + np.random.uniform(-0.15, 0.15),
                Q_IN_MIN, Q_IN_MAX
            ))
            self._disturbance_timer   = 0.0
            self._next_disturbance    = np.random.uniform(20.0, 60.0)

    # ── State accessors ───────────────────────────────────────────────────────

    @property
    def H_min(self) -> float:
        return H_MIN

    def is_safe(self) -> bool:
        return self.H_safe_min <= self.level <= self.H_safe_max

    def overflow(self) -> bool:
        return self.level >= self.H_max - 0.1

    def underflow(self) -> bool:
        return self.level <= self.H_min + 0.1

    def get_state(self) -> dict:
        return {
            "level":        round(self.level, 4),
            "q_in":         round(self.q_in, 4),
            "q_out":        round(self.outflow(), 4),
            "valve":        round(self.outlet_valve, 4),
            "safe":         self.is_safe(),
            "overflow":     self.overflow(),
            "underflow":    self.underflow(),
        }
