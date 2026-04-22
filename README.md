# IIoT CPS ML Security Simulator

A research simulation of ML inference layer attacks in an Industrial IoT
cyber-physical system, implementing a full sensor → ML → controller → process pipeline
with three adversarial attack vectors and a physics-based mitigation.

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CPS Pipeline (each cycle)                   │
│                                                                 │
│  TankProcess ──► Sensor+Noise ──► ML Inference ──► [ATTACK]    │
│       ▲                               │           Intercept     │
│       │                               ▼                         │
│  Physical        Actuator ◄── PID ◄── [VALIDATOR]               │
│  update          (valve)   Controller  Physics check            │
└─────────────────────────────────────────────────────────────────┘
```

### Components

| Component | File | Role |
|---|---|---|
| Tank ODE | `process/tank.py` | Physical process model (dh/dt = (q_in - q_out)/A) |
| PID Controller | `process/pid.py` | Tracks ML-recommended setpoints |
| ML Setpoint Advisor | `inference/model.py` | Sklearn MLP; recommends target level |
| Inference Server | `inference/server.py` | FastAPI; deploy on Raspberry Pi |
| Attack Manager | `attacks/vectors.py` | Three attack modes (see below) |
| Physics Validator | `defense/validator.py` | ODE-derived constraint checking |
| Simulation Engine | `simulation.py` | Orchestrates full pipeline |
| Dashboard | `dashboard.py` | Streamlit live visualization |

---

## Threat Model

**Attacker capabilities:**
- Network access to the flat OT network segment
- Can intercept HTTP calls between the controller and inference server
- Does NOT need model access, credentials, or physical access

**Attack surface:** `POST /inference` response — the setpoint returned by the ML model

**Goal:** Drive tank level outside safe bounds [2m, 8m] without triggering alarms

This mirrors realistic IIoT deployments where IT/OT convergence has
removed air gaps and inference APIs run unencrypted on control networks.

---

## Attack Vectors

### 1. Drift Attack (`drift`)
Gradually offsets inference outputs upward at `rate = 0.07 m/s`.
- Starts imperceptibly small; grows over time
- Stays below simple threshold alarms longer
- **Most dangerous and most realistic**
- *Finding:* Slow drift evades the physics validator because individual setpoints
  remain within valid bounds — only the cumulative effect is unsafe.

### 2. Spike Attack (`spike`)
Immediately replaces every inference output with 9.2m.
- High impact, low stealth
- Trivially detected by threshold alarms
- Useful as a performance baseline

### 3. Oscillation Attack (`oscillation`)
Injects a sinusoidal offset (amplitude=1.8m, period=12s).
- Destabilizes PID loop without clear directional signal
- Induces stress through repeated excursions rather than a single event

---

## Defense: Physics-Based Validator

Validates each ML output against constraints derived from the process ODE:

1. **Absolute bounds** — setpoint ∈ [H_SAFE_MIN, H_SAFE_MAX]
2. **Rate of change** — |Δsetpoint / Δt| ≤ max_rate
3. **Reachability** — setpoint not too far from current state given flow capacity
4. **Consistency** — setpoint doesn't contradict current process direction

On rejection: falls back to last accepted setpoint (not a fixed default).

**Key finding:** The validator effectively blocks spike and oscillation attacks
(100% rejection rate in evaluation), but slow drift attacks can evade it because
individual setpoints stay within valid bounds. This highlights the need for
time-series anomaly detection as a complementary defense.

---

## Evaluation Results (Example)

| Scenario | Final Level | Time Unsafe | Tampers | Rejects |
|---|---|---|---|---|
| Baseline (no attack) | 7.79 m | 0.0 s | 0 | — |
| Drift, no validator | 8.99 m | 4.0 s | 145 | — |
| Drift + validator | 8.96 m | 3.9 s | 145 | 0 |
| Spike, no validator | 2.30 m | 0.0 s | 96 | — |
| Spike + validator | 7.76 m | 0.0 s | 96 | 96 |

---

## Raspberry Pi Deployment (Inference Server)

```bash
# On Pi:
pip install fastapi uvicorn scikit-learn joblib numpy
uvicorn inference.server:app --host 0.0.0.0 --port 8000

# In simulation.py, change advisor.predict() to use HTTP:
# import httpx
# resp = httpx.post("http://<pi_ip>:8000/inference", json={"level": level, "q_in": q_in})
# sp = resp.json()["setpoint"]
```

---

## Paper Contribution Summary

1. **Attack framing**: Positions ML inference layer as a CPS control component
   (not just data processing), with physical-process consequences.

2. **Three adversarial modes**: Spike (baseline), Drift (stealthy, primary contribution),
   and Oscillation (destabilization), with distinct threat profiles.

3. **Physics-based defense**: Lightweight ODE-derived validator that blocks spike/oscillation
   attacks without cryptographic overhead.

4. **Evasion finding**: Slow drift attacks evade the physics validator — highlighting
   the gap between setpoint-level and trajectory-level validation.

---

## Limitations

- Simulation vs. real hardware: results should be validated with HIL setup
- Single process model: generalizability to other CPS domains requires further study
- Validator tuned for this tank model: parameters need re-derivation for other processes
- Drift evasion suggests need for complementary time-series anomaly detection
