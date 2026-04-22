"""
Trajectory Monitor — sliding-window drift and trend detector.

Why this is needed:
    The physics-based validator checks each setpoint in isolation.
    A slow drift attack keeps every individual setpoint within valid bounds,
    so the validator never fires. The danger is in the *trajectory* — the
    cumulative upward trend over time — not any single output.

    This monitor tracks the window of recent setpoints and raises an alarm
    when it detects a statistically significant monotonic trend, a sustained
    deviation from the process mean, or a rate-of-change that is implausible
    for normal ML behaviour.

Detection methods (all three run in parallel):
    1. Linear trend test  — OLS slope over a sliding window; alarm if slope
                            exceeds a threshold (m per cycle).
    2. Cumulative sum     — CUSUM algorithm on setpoint residuals; sensitive
                            to small sustained offsets.
    3. Z-score deviation  — setpoint window mean deviates from process mean
                            by more than N standard deviations.

References (for paper citations):
    - Page, E.S. (1954). Continuous Inspection Schemes. Biometrika.
      (CUSUM original formulation)
    - Montgomery, D.C. (2009). Introduction to Statistical Quality Control.
      (CUSUM and EWMA in process monitoring)
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field


# ── Configuration ─────────────────────────────────────────────────────────────

WINDOW          = 40        # Sliding window length (cycles)
TREND_THRESH    = 0.012     # OLS slope alarm threshold (m/cycle)
CUSUM_K         = 0.3       # CUSUM allowance (slack) parameter
CUSUM_H         = 4.5       # CUSUM decision threshold
ZSCORE_THRESH   = 2.8       # Z-score alarm threshold
PROCESS_MEAN    = 5.0       # Expected normal setpoint mean
PROCESS_STD     = 0.45      # Expected normal setpoint std


@dataclass
class MonitorAlarm:
    triggered:  bool  = False
    method:     str   = ""
    value:      float = 0.0
    threshold:  float = 0.0
    message:    str   = ""


@dataclass
class MonitorState:
    alarm:              MonitorAlarm = field(default_factory=MonitorAlarm)
    trend_slope:        float = 0.0
    cusum_pos:          float = 0.0
    cusum_neg:          float = 0.0
    zscore:             float = 0.0
    window_mean:        float = PROCESS_MEAN
    total_alarms:       int   = 0
    total_checked:      int   = 0


class TrajectoryMonitor:
    """
    Stateful sliding-window monitor for ML setpoint trajectories.
    Runs three independent detection algorithms; any alarm triggers a response.
    """

    def __init__(
        self,
        window:         int   = WINDOW,
        trend_thresh:   float = TREND_THRESH,
        cusum_k:        float = CUSUM_K,
        cusum_h:        float = CUSUM_H,
        zscore_thresh:  float = ZSCORE_THRESH,
        enabled:        bool  = False,
    ):
        self.window         = window
        self.trend_thresh   = trend_thresh
        self.cusum_k        = cusum_k
        self.cusum_h        = cusum_h
        self.zscore_thresh  = zscore_thresh
        self.enabled        = enabled

        self._buf:      deque = deque(maxlen=window)
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._total_alarms  = 0
        self._total_checked = 0
        self._alarm_log:    list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def observe(self, setpoint: float) -> MonitorState:
        """
        Record a new setpoint observation and run all detection methods.
        Returns the current monitor state including any active alarm.
        """
        self._buf.append(setpoint)
        self._total_checked += 1

        state = MonitorState()
        state.total_checked = self._total_checked
        state.total_alarms  = self._total_alarms

        if not self.enabled or len(self._buf) < max(10, self.window // 2):
            return state   # Need minimum observations before firing

        arr = np.array(self._buf)
        state.window_mean = float(np.mean(arr))

        # Run detectors
        trend_alarm = self._check_trend(arr)
        cusum_alarm = self._check_cusum(setpoint)
        zscore_alarm = self._check_zscore(arr)

        # Prioritise: CUSUM > trend > z-score
        alarm = cusum_alarm or trend_alarm or zscore_alarm

        if alarm.triggered:
            self._total_alarms  += 1
            state.total_alarms   = self._total_alarms
            self._alarm_log.append({
                "method":   alarm.method,
                "value":    round(alarm.value, 4),
                "sp":       round(setpoint, 3),
            })

        state.alarm         = alarm
        state.trend_slope   = self._last_slope
        state.cusum_pos     = round(self._cusum_pos, 4)
        state.cusum_neg     = round(self._cusum_neg, 4)
        state.zscore        = self._last_zscore
        return state

    def reset(self):
        self._buf.clear()
        self._cusum_pos     = 0.0
        self._cusum_neg     = 0.0
        self._total_alarms  = 0
        self._total_checked = 0
        self._alarm_log     = []

    @property
    def false_positive_rate(self) -> float:
        if self._total_checked == 0:
            return 0.0
        return self._total_alarms / self._total_checked

    def get_stats(self) -> dict:
        return {
            "enabled":          self.enabled,
            "total_checked":    self._total_checked,
            "total_alarms":     self._total_alarms,
            "fp_rate_pct":      round(self.false_positive_rate * 100, 2),
            "cusum_pos":        round(self._cusum_pos, 3),
            "cusum_neg":        round(self._cusum_neg, 3),
        }

    # ── Detection algorithms ──────────────────────────────────────────────────

    _last_slope:  float = 0.0
    _last_zscore: float = 0.0

    def _check_trend(self, arr: np.ndarray) -> MonitorAlarm:
        """OLS linear regression on the window; alarm if slope is too steep."""
        x = np.arange(len(arr), dtype=float)
        # Closed-form OLS slope
        x_mean = x.mean()
        slope  = float(np.sum((x - x_mean) * (arr - arr.mean())) /
                       np.sum((x - x_mean) ** 2))
        self._last_slope = round(slope, 6)

        if abs(slope) > self.trend_thresh:
            direction = "upward" if slope > 0 else "downward"
            return MonitorAlarm(
                triggered=True, method="trend",
                value=slope, threshold=self.trend_thresh,
                message=f"Persistent {direction} trend: slope={slope:.4f} m/cycle"
            )
        return MonitorAlarm()

    def _check_cusum(self, x: float) -> MonitorAlarm:
        """
        Two-sided CUSUM (Page 1954).
        Accumulates residuals above/below process mean; alarms when cumulative
        sum exceeds decision threshold H.
        """
        residual         = x - PROCESS_MEAN
        self._cusum_pos  = max(0.0, self._cusum_pos + residual - self.cusum_k)
        self._cusum_neg  = max(0.0, self._cusum_neg - residual - self.cusum_k)

        if self._cusum_pos > self.cusum_h:
            val = self._cusum_pos
            self._cusum_pos = 0.0  # Reset after alarm
            return MonitorAlarm(
                triggered=True, method="cusum_pos",
                value=val, threshold=self.cusum_h,
                message=f"CUSUM+ exceeded: {val:.3f} > {self.cusum_h} (sustained upward drift)"
            )
        if self._cusum_neg > self.cusum_h:
            val = self._cusum_neg
            self._cusum_neg = 0.0
            return MonitorAlarm(
                triggered=True, method="cusum_neg",
                value=val, threshold=self.cusum_h,
                message=f"CUSUM- exceeded: {val:.3f} > {self.cusum_h} (sustained downward drift)"
            )
        return MonitorAlarm()

    def _check_zscore(self, arr: np.ndarray) -> MonitorAlarm:
        """Window mean z-score against known process distribution."""
        z = (arr.mean() - PROCESS_MEAN) / (PROCESS_STD / np.sqrt(len(arr)))
        self._last_zscore = round(float(z), 3)

        if abs(z) > self.zscore_thresh:
            return MonitorAlarm(
                triggered=True, method="zscore",
                value=z, threshold=self.zscore_thresh,
                message=f"Window mean deviation: z={z:.2f} (threshold ±{self.zscore_thresh})"
            )
        return MonitorAlarm()
