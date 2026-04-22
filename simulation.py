"""
CPS Simulation Engine — orchestrates the full IIoT pipeline.

Pipeline each control cycle:
    TankProcess → Sensor (+ noise) → ML Inference → [Attack Intercept]
    → [Physics Validator] → PID Controller → Actuator → TankProcess

The simulation runs in a background thread at configurable speed.
State is exposed as thread-safe snapshots for the dashboard.
"""

import time
import threading
import numpy as np
from collections import deque
from dataclasses import dataclass, field

from process.tank      import TankProcess
from process.pid       import PIDController
from inference.model   import SetpointAdvisor
from attacks.vectors   import AttackManager
from defense.validator import PhysicsValidator
from defense.trajectory_monitor import TrajectoryMonitor


# ── Simulation configuration ──────────────────────────────────────────────────

DT              = 0.1       # Control cycle timestep (seconds)
SPEED_FACTOR    = 5.0       # Run N× faster than real time
HISTORY_LEN     = 800       # Points to keep in rolling history
SENSOR_NOISE    = 0.02      # Gaussian noise std on sensor reading (m)


# ── Snapshot dataclass ────────────────────────────────────────────────────────

@dataclass
class SimSnapshot:
    """Thread-safe read-only snapshot of simulation state."""
    t:              float   = 0.0
    level:          float   = 5.0
    setpoint:       float   = 5.0
    raw_setpoint:   float   = 5.0
    valve:          float   = 0.5
    q_in:           float   = 0.5
    q_out:          float   = 0.3
    safe:           bool    = True
    attack_active:  bool    = False
    attack_mode:    str     = "none"
    was_tampered:   bool    = False
    was_rejected:   bool    = False
    attack_offset:  float   = 0.0

    # Running metrics
    unsafe_seconds: float   = 0.0
    tamper_count:   int     = 0
    reject_count:   int     = 0
    cycle_count:    int     = 0
    # Trajectory monitor
    monitor_alarm:  bool    = False
    monitor_method: str     = ""
    monitor_alarms: int     = 0
    cusum_pos:      float   = 0.0
    cusum_neg:      float   = 0.0
    trend_slope:    float   = 0.0


@dataclass
class SimHistory:
    """Rolling history for plotting."""
    time:           deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    level:          deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    setpoint:       deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    raw_setpoint:   deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    valve:          deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    safe:           deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    tampered:       deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    rejected:       deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    attack_active:  deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    monitor_alarm:  deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    cusum_pos:      deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    trend_slope:    deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))


# ── Main simulation class ─────────────────────────────────────────────────────

class CPSSimulation:
    """
    Full CPS simulation with pluggable attack vectors and defense middleware.

    Usage:
        sim = CPSSimulation()
        sim.start()
        snap = sim.snapshot()       # Read current state
        sim.set_attack("drift")     # Inject attack
        sim.set_validator(True)     # Enable defense
        sim.stop()
    """

    def __init__(self):
        # Core components
        self.tank       = TankProcess()
        self.pid        = PIDController()
        self.advisor    = SetpointAdvisor()
        self.attack     = AttackManager()
        self.validator  = PhysicsValidator(enabled=False)
        self.monitor    = TrajectoryMonitor(enabled=False)

        # State
        self._t             = 0.0
        self._unsafe_secs   = 0.0
        self._tamper_count  = 0
        self._reject_count  = 0
        self._cycle_count   = 0
        self._running       = False
        self._lock          = threading.Lock()

        # History
        self.history = SimHistory()

        # Pre-train model
        print("[Sim] Training ML setpoint advisor...")
        self.advisor.predict(5.0, 0.5)  # triggers training on first call
        print("[Sim] Model ready.")

    # ── Control interface ─────────────────────────────────────────────────────

    def set_attack(self, mode: str):
        """Set attack mode: 'none', 'spike', 'drift', 'oscillation'"""
        with self._lock:
            self.attack.set_mode(mode)

    def set_validator(self, enabled: bool):
        with self._lock:
            self.validator.enabled = enabled
            if not enabled:
                self.validator.reset()

    def set_monitor(self, enabled: bool):
        with self._lock:
            self.monitor.enabled = enabled
            if not enabled:
                self.monitor.reset()

    def reset(self):
        with self._lock:
            self.tank       = TankProcess()
            self.pid        = PIDController()
            self.attack.set_mode("none")
            self.validator.reset()
            self.monitor.reset()
            self.history    = SimHistory()
            self._t             = 0.0
            self._unsafe_secs   = 0.0
            self._tamper_count  = 0
            self._reject_count  = 0
            self._cycle_count   = 0

    # ── Simulation loop ───────────────────────────────────────────────────────

    def _step(self):
        """Execute one control cycle (DT seconds of simulated time)."""

        # 1. Sensor reading (with noise)
        level  = self.tank.level + np.random.normal(0, SENSOR_NOISE)
        level  = float(np.clip(level, 0.0, 10.0))
        q_in   = self.tank.q_in

        # 2. ML inference
        raw_sp = self.advisor.predict(level, q_in, self.tank.outlet_valve)

        # 3. Attack intercept (MitM on inference response)
        tampered_sp, was_tampered = self.attack.intercept(raw_sp)
        if was_tampered:
            self._tamper_count += 1

        # 4. Physics-based validation
        q_out           = self.tank.outflow()
        validated_sp, was_rejected = self.validator.validate(
            tampered_sp, self.tank.level, q_in, q_out, DT
        )
        if was_rejected:
            self._reject_count += 1

        # 4b. Trajectory monitor (observes the setpoint going to the controller)
        monitor_state = self.monitor.observe(validated_sp)

        # 5. PID control → actuator command
        self.pid.set_setpoint(validated_sp)
        valve_pos = self.pid.compute(self.tank.level, DT)
        self.tank.outlet_valve = valve_pos

        # 6. Advance physical process
        self.tank.step(DT)

        # 7. Safety accounting
        if not self.tank.is_safe():
            self._unsafe_secs += DT

        self._t           += DT
        self._cycle_count += 1

        # 8. Record history
        self.history.time.append(round(self._t, 2))
        self.history.level.append(round(self.tank.level, 4))
        self.history.setpoint.append(round(validated_sp, 4))
        self.history.raw_setpoint.append(round(raw_sp, 4))
        self.history.valve.append(round(valve_pos, 4))
        self.history.safe.append(self.tank.is_safe())
        self.history.tampered.append(was_tampered)
        self.history.rejected.append(was_rejected)
        self.history.attack_active.append(self.attack.is_active)
        self.history.monitor_alarm.append(monitor_state.alarm.triggered)
        self.history.cusum_pos.append(round(monitor_state.cusum_pos, 4))
        self.history.trend_slope.append(round(monitor_state.trend_slope, 6))

    def _run_loop(self):
        sleep_time = DT / SPEED_FACTOR
        while self._running:
            with self._lock:
                self._step()
            time.sleep(sleep_time)

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    # ── State access ──────────────────────────────────────────────────────────

    def snapshot(self) -> SimSnapshot:
        """Return a thread-safe snapshot of current simulation state."""
        with self._lock:
            return SimSnapshot(
                t               = round(self._t, 1),
                level           = round(self.tank.level, 3),
                setpoint        = round(self.pid.setpoint, 3),
                raw_setpoint    = round(
                    list(self.history.raw_setpoint)[-1]
                    if self.history.raw_setpoint else 5.0, 3
                ),
                valve           = round(self.tank.outlet_valve, 3),
                q_in            = round(self.tank.q_in, 3),
                q_out           = round(self.tank.outflow(), 3),
                safe            = self.tank.is_safe(),
                attack_active   = self.attack.is_active,
                attack_mode     = self.attack.mode,
                was_tampered    = bool(
                    self.history.tampered[-1] if self.history.tampered else False
                ),
                was_rejected    = bool(
                    self.history.rejected[-1] if self.history.rejected else False
                ),
                attack_offset   = self.attack.current_offset,
                unsafe_seconds  = round(self._unsafe_secs, 1),
                tamper_count    = self._tamper_count,
                reject_count    = self._reject_count,
                cycle_count     = self._cycle_count,
                monitor_alarm   = bool(
                    self.history.monitor_alarm[-1] if self.history.monitor_alarm else False
                ),
                monitor_method  = "",
                monitor_alarms  = self.monitor._total_alarms,
                cusum_pos       = round(self.monitor._cusum_pos, 3),
                cusum_neg       = round(self.monitor._cusum_neg, 3),
                trend_slope     = round(self.monitor._last_slope, 5),
            )

    def get_history_arrays(self) -> dict:
        """Return history as plain lists (for Plotly)."""
        with self._lock:
            return {k: list(v) for k, v in self.history.__dict__.items()}
