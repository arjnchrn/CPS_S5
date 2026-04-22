"""
PID Controller — drives the outlet valve to maintain ML-recommended setpoints.

The controller takes the ML inference output as its setpoint reference,
making the ML layer a direct participant in the closed control loop.
"""


class PIDController:
    def __init__(
        self,
        Kp: float = 0.9,
        Ki: float = 0.06,
        Kd: float = 0.03,
        output_min: float = 0.0,
        output_max: float = 1.0,
        windup_limit: float = 10.0,
    ):
        self.Kp           = Kp
        self.Ki           = Ki
        self.Kd           = Kd
        self.output_min   = output_min
        self.output_max   = output_max
        self.windup_limit = windup_limit

        self.setpoint     = 5.0
        self._integral    = 0.0
        self._prev_error  = 0.0
        self._initialized = False

    def set_setpoint(self, sp: float):
        self.setpoint = sp

    def compute(self, measurement: float, dt: float) -> float:
        """Compute valve position given current tank level and timestep."""
        if dt <= 0:
            return self._clamp(
                self.Kp * (self.setpoint - measurement)
            )

        error         = self.setpoint - measurement
        self._integral = float(
            max(-self.windup_limit,
                min(self.windup_limit, self._integral + error * dt))
        )

        if self._initialized:
            derivative = (error - self._prev_error) / dt
        else:
            derivative        = 0.0
            self._initialized = True

        self._prev_error = error

        output = (
            self.Kp * error
            + self.Ki * self._integral
            + self.Kd * derivative
        )
        return self._clamp(output)

    def reset(self):
        self._integral    = 0.0
        self._prev_error  = 0.0
        self._initialized = False

    def _clamp(self, v: float) -> float:
        return max(self.output_min, min(self.output_max, v))
