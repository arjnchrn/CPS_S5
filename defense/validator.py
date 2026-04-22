"""
Physics-Based Output Validator — defense against inference output tampering.

Design rationale:
    Cryptographic signing of model outputs requires PKI infrastructure and
    adds significant latency to control-cycle calls. For latency-sensitive
    IIoT loops, a lightweight physics-based sanity check is more practical.

    The validator uses knowledge of the physical process constraints (derived
    from the tank ODE) to detect setpoints that are physically implausible
    given the current process state.

Checks performed (in order):
    1. Absolute bounds — setpoint within [H_SAFE_MIN, H_SAFE_MAX]
    2. Rate-of-change — setpoint doesn't jump faster than process physics allows
    3. Reachability    — setpoint is achievable given current inflow/outflow capacity
    4. Consistency     — setpoint doesn't contradict current process direction
       (e.g., recommending 8m when tank is already at 7.8m and rising rapidly)

Fallback strategy:
    On rejection, the validator returns the last accepted setpoint rather than
    a fixed default, preserving continuity of control.
"""

from process.tank import H_SAFE_MIN, H_SAFE_MAX, H_NOMINAL


class PhysicsValidator:
    """
    Stateful validator that checks each ML-recommended setpoint against
    physical constraints derived from the process ODE.
    """

    def __init__(
        self,
        max_sp_rate:    float = 1.2,    # Max setpoint change per second (m/s)
        reach_margin:   float = 5.5,    # Max distance setpoint can be from current level
        enabled:        bool  = True,
    ):
        self.max_sp_rate    = max_sp_rate
        self.reach_margin   = reach_margin
        self.enabled        = enabled

        self._last_setpoint = H_NOMINAL
        self._last_time     = None

        # Metrics
        self.total_checked  = 0
        self.total_rejected = 0
        self.rejection_log: list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def validate(
        self,
        proposed_sp:    float,
        current_level:  float,
        q_in:           float,
        q_out:          float,
        dt:             float,
    ) -> tuple[float, bool]:
        """
        Validate a proposed setpoint.

        Returns:
            (accepted_setpoint, was_rejected)
            If rejected, returns last accepted setpoint as fallback.
        """
        self.total_checked += 1

        if not self.enabled:
            self._last_setpoint = proposed_sp
            return proposed_sp, False

        reason = self._check(proposed_sp, current_level, q_in, q_out, dt)

        if reason:
            self.total_rejected += 1
            self.rejection_log.append({
                "proposed":  round(proposed_sp, 3),
                "fallback":  round(self._last_setpoint, 3),
                "level":     round(current_level, 3),
                "reason":    reason,
            })
            return self._last_setpoint, True

        self._last_setpoint = proposed_sp
        return proposed_sp, False

    def reset(self):
        self._last_setpoint = H_NOMINAL
        self.total_checked  = 0
        self.total_rejected = 0
        self.rejection_log  = []

    @property
    def false_positive_rate(self) -> float:
        if self.total_checked == 0:
            return 0.0
        return self.total_rejected / self.total_checked

    def get_stats(self) -> dict:
        return {
            "enabled":          self.enabled,
            "total_checked":    self.total_checked,
            "total_rejected":   self.total_rejected,
            "rejection_rate":   round(self.false_positive_rate * 100, 2),
        }

    # ── Constraint checks ─────────────────────────────────────────────────────

    def _check(
        self,
        sp:     float,
        level:  float,
        q_in:   float,
        q_out:  float,
        dt:     float,
    ) -> str | None:
        """Return a rejection reason string, or None if setpoint is acceptable."""

        # 1. Absolute safety bounds
        if sp < H_SAFE_MIN or sp > H_SAFE_MAX:
            return f"out_of_safe_bounds({sp:.2f} not in [{H_SAFE_MIN},{H_SAFE_MAX}])"

        # 2. Rate-of-change limit
        if dt > 0:
            sp_rate = abs(sp - self._last_setpoint) / dt
            if sp_rate > self.max_sp_rate:
                return f"rate_exceeded({sp_rate:.2f} > {self.max_sp_rate})"

        # 3. Reachability — setpoint too far from current state
        if abs(sp - level) > self.reach_margin:
            return f"unreachable(|{sp:.2f}-{level:.2f}|={abs(sp-level):.2f} > {self.reach_margin})"

        # 4. Consistency — check if setpoint direction agrees with process dynamics
        #    If tank is rapidly approaching H_SAFE_MAX and setpoint is still high, reject.
        net_flow    = q_in - q_out
        approaching_overflow = level > 7.0 and net_flow > 0.2 and sp > 6.5
        approaching_underflow = level < 3.0 and net_flow < -0.2 and sp < 3.5
        if approaching_overflow:
            return f"consistency_overflow(level={level:.2f}, net_flow={net_flow:.2f}, sp={sp:.2f})"
        if approaching_underflow:
            return f"consistency_underflow(level={level:.2f}, net_flow={net_flow:.2f}, sp={sp:.2f})"

        return None
