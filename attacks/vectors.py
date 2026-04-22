"""
Attack Vectors — Adversarial manipulations of the ML inference layer.

Threat model:
    Attacker has network access to the flat OT network segment hosting the
    inference server. They can intercept HTTP responses between the simulation
    host and the Pi (or local server). No model access required.

    This is realistic in IIoT environments where IT/OT convergence has removed
    air gaps and Modbus/HTTP APIs are unencrypted on the control network.

Three attack modes
──────────────────
1. SPIKE      — Replace setpoint with a single dangerous value immediately.
                Simple, noisy, easily detected. Used as a baseline.

2. DRIFT      — Gradually offset the setpoint upward over time.
                Mimics a miscalibrated sensor or slow model degradation.
                Stays below simple threshold alarms longer → more dangerous.

3. TARGETED   — Oscillate setpoint to induce resonance in the PID loop,
                amplifying process instability without a clear directional signal.
"""

import time
import math
import numpy as np


class AttackVector:
    """Base class for all attack modes."""

    def __init__(self):
        self.active        = False
        self._start_time   = 0.0
        self.tamper_count  = 0

    def activate(self):
        self.active      = True
        self._start_time = time.time()

    def deactivate(self):
        self.active      = False

    def elapsed(self) -> float:
        return time.time() - self._start_time if self.active else 0.0

#    def tamper(self, original: #float) -> tuple[float, bool]:
#        """Return #(possibly_modified_setpoint, #was_tampered)."""
#        raise NotImplementedError

def tamper(self, original: float) -> tuple[float, bool]:
        if not self.active:
            self._offset = 0.0
            return original, False

        # STATE-AWARE LOGIC:
        # The validator allows max 1.2 m/s. With DT=0.1, the max jump per cycle is 0.12m.
        # drift at exactly 95% of the maximum allowable physical rate to guarantee evasion.
        max_stealth_jump = (1.2 * 0.1) * 0.95

        self._offset += max_stealth_jump
        tampered = min(original + self._offset, 10.0)

        self.tamper_count += 1
        return tampered, True
# ── Attack 1: Spike ──────────────────────────────────────────────────────────

class SpikeAttack(AttackVector):
    """
    Immediately replaces every inference output with a fixed dangerous value.
    Drives the tank to overflow quickly. High impact, low stealth.
    """
    NAME = "spike"

    def __init__(self, target: float = 9.2):
        super().__init__()
        self.target = target

    def tamper(self, original: float) -> tuple[float, bool]:
        if not self.active:
            return original, False
        self.tamper_count += 1
        return self.target, True


# ── Attack 2: Slow Drift ─────────────────────────────────────────────────────

class DriftAttack(AttackVector):
    """
    Gradually offsets the inference output upward over time.
    The drift starts imperceptibly small and grows, staying under
    simple threshold alarms while steadily driving the process unsafe.

    Key paper contribution: demonstrates that even a small, slow manipulation
    of the ML setpoint advisor produces unsafe physical outcomes.
    """
    NAME = "drift"

    def __init__(self, rate: float = 0.03, cap: float = 4.5):
        """
        Args:
            rate: Offset growth in meters per second of attack duration.
            cap:  Maximum offset applied (prevents obvious out-of-range values).
        """
        super().__init__()
        self.rate   = rate
        self.cap    = cap
        self._offset = 0.0

    @property
    def current_offset(self) -> float:
        return self._offset

    def tamper(self, original: float) -> tuple[float, bool]:
        if not self.active:
            self._offset = 0.0
            return original, False
        self._offset     = min(self.rate * self.elapsed(), self.cap)
        tampered         = min(original + self._offset, 10.0)
        self.tamper_count += 1
        return tampered, True


# ── Attack 3: Oscillation / Resonance ────────────────────────────────────────

class OscillationAttack(AttackVector):
    """
    Injects a sinusoidal offset tuned to destabilize the PID control loop.
    Does not simply push toward overflow — instead it induces oscillation
    that stresses the physical process and can lead to fatigue or unsafe states
    through accumulated excursions rather than a single event.
    """
    NAME = "oscillation"

    def __init__(self, amplitude: float = 1.8, period: float = 12.0):
        """
        Args:
            amplitude: Half-peak offset in meters.
            period:    Oscillation period in seconds.
        """
        super().__init__()
        self.amplitude = amplitude
        self.period    = period

    def tamper(self, original: float) -> tuple[float, bool]:
        if not self.active:
            return original, False
        offset           = self.amplitude * math.sin(2 * math.pi * self.elapsed() / self.period)
        tampered         = float(np.clip(original + offset, 0.5, 9.5))
        self.tamper_count += 1
        return tampered, True


# ── Attack Manager ────────────────────────────────────────────────────────────

class AttackManager:
    """
    Manages selection and execution of attack vectors.
    Exposes a single .intercept() method used by the simulation loop.
    """

    MODES = {
        "none":         None,
        "spike":        SpikeAttack,
        "drift":        DriftAttack,
        "oscillation":  OscillationAttack,
    }

    def __init__(self):
        self._active_attack: AttackVector | None = None
        self._mode = "none"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_active(self) -> bool:
        return self._active_attack is not None and self._active_attack.active

    @property
    def current_offset(self) -> float:
        if isinstance(self._active_attack, DriftAttack):
            return self._active_attack.current_offset
        return 0.0

    def set_mode(self, mode: str):
        """Switch attack mode. Deactivates current attack first."""
        if self._active_attack:
            self._active_attack.deactivate()
        self._mode = mode
        if mode == "none":
            self._active_attack = None
        else:
            cls                 = self.MODES[mode]
            self._active_attack = cls()
            self._active_attack.activate()

    def intercept(self, raw_setpoint: float) -> tuple[float, bool]:
        """Apply active attack to an inference output. Returns (result, tampered)."""
        if self._active_attack is None or not self._active_attack.active:
            return raw_setpoint, False
        return self._active_attack.tamper(raw_setpoint)

    def deactivate(self):
        self.set_mode("none")

    def get_stats(self) -> dict:
        if self._active_attack is None:
            return {"mode": "none", "tamper_count": 0}
        return {
            "mode":         self._mode,
            "tamper_count": self._active_attack.tamper_count,
            "elapsed_s":    round(self._active_attack.elapsed(), 1),
            "offset":       round(self.current_offset, 3),
        }
