# IIoT CPS Security Review & ML Inference Threat Model

> Reference document for the CPS simulation project.
> Covers the IIoT security landscape, the ML inference attack surface,
> structured threat models, and mapping to simulation scenarios.

---

## 1. IIoT / CPS Security Landscape

### 1.1 The Convergence Problem

Traditional industrial control systems (ICS) operated on isolated networks — the
"air gap" was the primary security boundary. IT/OT convergence over the past decade
has systematically eliminated this boundary:

- **Cloud connectivity**: SCADA/HMI systems now route telemetry to cloud analytics platforms
- **Remote access**: VPN and remote desktop access introduced persistent network paths
- **IP-based protocols**: Proprietary serial protocols (Modbus RTU, Profibus) replaced
  by TCP/IP variants (Modbus TCP, EtherNet/IP, PROFINET) that are scannable and exploitable
- **COTS hardware**: PLCs and RTUs now run Windows, Linux, and embedded Linux on x86/ARM

The result: IIoT networks increasingly resemble enterprise IT networks in topology while
retaining the safety-critical properties of operational technology.

### 1.2 The Purdue Reference Model (Attack Surface Mapping)

```
Level 5  ─── Enterprise IT (ERP, email, internet)
              ↕  [IT/OT DMZ — primary attack path]
Level 4  ─── Site business planning, production scheduling
Level 3  ─── Operations management (MES, historian, SCADA)
              ↕  [ML inference servers often sit here or at Level 2]
Level 2  ─── Area supervisory control (HMI, engineering workstations)
Level 1  ─── Basic control (PLCs, DCS, local controllers)
Level 0  ─── Physical process (sensors, actuators, field devices)
```

**Where ML fits**: In IIoT deployments, ML inference nodes typically occupy
Level 2–3 boundary, serving as:
- Predictive maintenance engines (anomaly detection on Level 0 telemetry)
- Adaptive setpoint advisors (adjusting Level 1 controller references)
- Process optimization models (long-horizon scheduling and control)

**Why this matters for security**: A model at Level 2–3 that influences Level 1
controllers has a *physical consequence chain*. Compromising it is not a data breach —
it is a process manipulation attack with potential for equipment damage, production loss,
or safety system activation.

### 1.3 Representative Real-World Incidents

| Incident | Year | Relevance |
|---|---|---|
| Stuxnet | 2010 | First confirmed ICS-targeted malware; manipulated PLC setpoints to destroy centrifuges while reporting normal to operators |
| Ukraine Power Grid | 2015–16 | SCADA compromise → manual breaker tripping; demonstrated IT→OT lateral movement |
| TRITON/TRISIS | 2017 | Targeted Schneider Electric Safety Instrumented Systems (SIS); attempted to disable safety shutdowns |
| Oldsmar Water Treatment | 2021 | Remote access exploit; operator observed setpoint changes in real time (manual intervention prevented harm) |
| Colonial Pipeline | 2021 | IT-side ransomware; OT network precautionarily shut down (demonstrates IT/OT risk coupling) |

**The TRITON incident is the most relevant precedent**: it specifically targeted the
safety layer — the system designed to catch control failures. An ML-based safety monitor
is a modern analogue of the SIS layer that TRITON targeted.

---

## 2. ML Inference as a Control Component

### 2.1 Roles ML Plays in IIoT Control Loops

**Role 1: Setpoint Advisor** *(this simulation)*
The model recommends a target value for a downstream PID or cascade controller.
The controller trusts this value; the ML output directly shapes the actuator command.
Attack impact: immediate control deviation proportional to setpoint manipulation.

**Role 2: Anomaly Detector / Safety Monitor**
The model classifies process states as normal/anomalous and triggers alarms or
safety shutdowns. Attack impact: suppression of legitimate alarms (evasion) or
injection of false alarms (denial of service).

**Role 3: Predictive Maintenance Engine**
The model predicts equipment failure from vibration, temperature, or pressure trends.
Attack impact: delayed maintenance (accelerated equipment degradation) or false
positives (unnecessary downtime).

**Role 4: Process Optimization / Scheduling**
The model optimises production schedules, energy use, or material flow.
Attack impact: economic damage, reduced throughput, supply chain disruption.

### 2.2 Why the Inference Serving Layer is the Weakest Link

The ML model itself is typically stored as a binary artifact (ONNX, TFLite, `.pkl`).
The *serving infrastructure* — the REST API that makes the model accessible to
controllers — inherits all the vulnerabilities of web services while being deployed
in environments with minimal web security posture:

- No TLS (control networks assumed trusted)
- No authentication on inference endpoints (latency budget prohibits it)
- No response integrity verification (no HMAC/signature on predictions)
- No rate limiting (control loop calls at fixed high frequency)
- Flat network topology (any node can reach any other node on the OT subnet)

This is the attack surface exploited in this simulation: the HTTP response body of
`POST /inference` is tampered without any server-side or client-side detection.

---

## 3. Threat Model

### 3.1 Attacker Taxonomy

#### Threat Actor A — Lateral Movement Attacker (Primary)
**Access**: Initial foothold via IT network (phishing, VPN exploit, supply chain).
Lateral movement through IT/OT DMZ to OT network segment.
**Capabilities**: Network packet interception and modification (MitM).
No direct access to inference server, model files, or controller logic.
**Motivation**: Process disruption, sabotage, extortion.
**Mapped attacks**: Output tampering (spike, drift, oscillation).

#### Threat Actor B — Insider / Privileged Access
**Access**: Legitimate OT network access (contractor, disgruntled employee, compromised credential).
**Capabilities**: Can access inference server directly; can modify model files, replace models,
modify serving configuration.
**Motivation**: Sabotage, IP theft, competitive espionage.
**Mapped attacks**: Model substitution, poisoned model deployment.

#### Threat Actor C — Supply Chain Attacker
**Access**: Compromises model training pipeline, CI/CD system, or model registry.
**Capabilities**: Injects malicious behaviour into model at training or packaging time.
**Motivation**: Nation-state disruption, long-term persistent access.
**Mapped attacks**: Training-time data poisoning, backdoor injection, trojanised model.

### 3.2 Attack Trees

#### Tree 1: Output Tampering (Threat Actor A) — *Implemented in simulation*

```
GOAL: Drive tank level to unsafe state
│
├── [AND] Gain network access to OT segment
│   ├── Phish IT employee → VPN access
│   └── Exploit unpatched DMZ device
│
└── [AND] Intercept inference API traffic
    ├── ARP spoofing / passive sniffing (unencrypted HTTP)
    └── [CHOOSE attack mode]
        ├── Spike: replace setpoint with fixed high value
        │   └── Fast, noisy, easily detected
        ├── Drift: gradually offset setpoint over time
        │   └── Slow, stealthy, evades threshold alarms
        └── Oscillation: sinusoidal offset
            └── Destabilises PID, hard to attribute
```

#### Tree 2: Model Substitution (Threat Actor B)

```
GOAL: Embed persistent malicious behaviour in inference layer
│
├── [AND] Obtain write access to model storage
│   ├── Credential theft (keylogger, reuse)
│   └── Exploit model server API (upload endpoint)
│
└── [AND] Craft substitute model
    ├── Same architecture, output range, API signature
    ├── Normal behaviour under observation
    └── Triggered deviation under specific conditions
        ├── Time-based trigger (activates at set time)
        ├── State-based trigger (activates when level > threshold)
        └── Input-based trigger (specific sensor pattern)
```

#### Tree 3: Training-Time Poisoning (Threat Actor C)

```
GOAL: Corrupt model behaviour before deployment
│
├── [AND] Access training data pipeline
│   ├── Compromise data historian → inject false training samples
│   └── Poison data lake / feature store
│
└── [EFFECT] Model learns biased decision boundary
    ├── Systematic setpoint bias (under-recommends during peak load)
    └── Backdoor: normal behaviour except on trigger pattern
```

### 3.3 STRIDE Analysis — Inference API Endpoint

| Threat | Example | Mitigation |
|---|---|---|
| **S**poofing | Attacker impersonates inference server | Mutual TLS, server certificate pinning |
| **T**ampering | MitM modifies prediction value in transit | HMAC response signing, TLS |
| **R**epudiation | No log of what setpoints were served | Signed inference logs with timestamps |
| **I**nformation disclosure | Inference inputs reveal process state | Encrypt API traffic |
| **D**enial of service | Flood inference endpoint → control loop stalls | Rate limiting, timeout fallback |
| **E**levation of privilege | Exploit server RCE → replace model | Input validation, container isolation |

### 3.4 Attack Classification by Detectability

```
              HIGH IMPACT
                   │
    Model          │  Drift Attack
    Substitution   │  (stealthy, cumulative)
                   │
    ───────────────┼─────────────────── DETECTION DIFFICULTY
    EASY           │                           HARD
                   │
    Spike Attack   │  Oscillation
    (obvious,      │  (moderate impact,
    fast)          │  ambiguous signal)
                   │
              LOW IMPACT
```

The **drift attack** occupies the most dangerous quadrant: high physical impact,
difficult to detect because no single inference output is obviously wrong.
This is the primary contribution of this work.

---

## 4. Defense Landscape

### 4.1 Cryptographic Defenses

**TLS on inference API**: Prevents passive eavesdropping and basic MitM.
Limitation: Adds 1–5ms latency per call; still requires certificate management on OT devices.

**HMAC response signing**: Server signs each response with a shared secret; client verifies.
Prevents tampering even if network is compromised.
Limitation: Key management overhead; doesn't help if server is compromised.

**Model integrity verification**: Hash the model artifact; verify on load and periodically.
Detects model substitution.
Limitation: Doesn't catch poisoned models with the correct hash (training-time attacks).

### 4.2 Process-Level Defenses (This Work)

**Physics-based output validator** *(implemented)*:
Checks each setpoint against ODE-derived constraints.
Effective against: spike, oscillation.
Gap: slow drift attacks keep setpoints within bounds — not detected.

**Trajectory monitor / CUSUM** *(implemented)*:
Detects sustained trends in the setpoint time series.
Effective against: drift (primary contribution).
Gap: requires sufficient observations before firing; has false positive rate under
highly variable normal operation.

**Complementary use**: The two defenses are architecturally complementary.
The validator catches instantaneous violations; the monitor catches temporal violations.
Together they cover both attack dimensions.

### 4.3 Defense Comparison Table

| Defense | Spike | Drift | Oscillation | Latency | Infrastructure |
|---|---|---|---|---|---|
| TLS only | ✗ | ✗ | ✗ | +2ms | PKI needed |
| HMAC signing | ✓ | ✓ | ✓ | +1ms | Key mgmt |
| Physics validator | ✓ | ✗ | ✓ | <0.1ms | None |
| Trajectory monitor | ✗ | ✓ | Partial | <0.1ms | None |
| Validator + Monitor | ✓ | ✓ | ✓ | <0.2ms | None |

The **validator + monitor** combination achieves full coverage with negligible
latency overhead and no external infrastructure requirements — making it
the most practical choice for latency-sensitive IIoT control loops.

---

## 5. Research Gaps and Open Problems

1. **Drift evasion**: Can an attacker tune drift rate to evade CUSUM while still
   achieving unsafe outcomes? What is the minimum detectable drift rate?

2. **Adaptive attacks**: An attacker who knows the validator constraints can craft
   outputs that technically pass all checks while systematically biasing the process.

3. **Multi-model pipelines**: What happens when several ML models compose (output of
   one is input of another)? Does error amplify or cancel?

4. **Transferability to other processes**: How do validator parameters generalise
   across different physical process models (reactor, power grid, pipeline)?

5. **Hardware-in-the-loop validation**: Do simulation results hold on real hardware
   with physical sensor noise, communication jitter, and actuator hysteresis?

---

## 6. Paper Positioning

This work sits at the intersection of three literature bodies:

- **Adversarial ML in CPS** (Fawzi et al., Chen et al.): focuses on evasion and
  robustness of ML classifiers used as anomaly detectors.
  *Gap addressed*: we study setpoint manipulation (regression output tampering)
  rather than classification evasion.

- **ICS/SCADA security** (Stouffer et al. NIST SP 800-82, Langner et al.):
  focuses on protocol-level attacks (Modbus, DNP3, EtherNet/IP).
  *Gap addressed*: we study the ML serving layer as a new attack surface.

- **Physics-based anomaly detection** (Urbina et al., Cárdenas et al.):
  uses process models to detect sensor spoofing.
  *Extension*: we apply physics-based validation to *actuator commands* (setpoints)
  rather than sensor readings.

**Novelty claim**: The drift attack demonstrates that slow, cumulative manipulation of
an ML setpoint advisor can drive a physical process to an unsafe state while evading
both network-layer detection and point-wise physics validation — and that
trajectory-level statistical monitoring (CUSUM) closes this gap.
