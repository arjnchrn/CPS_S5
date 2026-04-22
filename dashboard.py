"""
IIoT CPS Security Simulator — Streamlit Dashboard

Run:
    streamlit run dashboard.py

Controls:
    - Attack Mode selector: none / spike / drift / oscillation
    - Validator toggle: enable / disable physics-based defense
    - Reset button: restart simulation
"""

import time
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from simulation import CPSSimulation

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="IIoT CPS Security Simulator",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme constants ───────────────────────────────────────────────────────────

CLR_SAFE        = "#00e5a0"
CLR_DANGER      = "#ff4b4b"
CLR_WARN        = "#ffa733"
CLR_NEUTRAL     = "#4a9eff"
CLR_TAMPERED    = "#ff4b4b"
CLR_RAW         = "#888888"
CLR_VALIDATED   = "#00e5a0"
CLR_BG          = "#0f1117"
CLR_PANEL       = "#1a1d27"
CLR_BORDER      = "#2a2d3e"

SAFE_MAX = 8.0
SAFE_MIN = 2.0

# ── Stylesheet ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0f1117;
    color: #e0e4f0;
}

.stApp { background-color: #0f1117; }

.metric-card {
    background: #1a1d27;
    border: 1px solid #2a2d3e;
    border-radius: 12px;
    padding: 18px 22px;
    text-align: center;
    margin-bottom: 8px;
}
.metric-label {
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    line-height: 1;
}
.status-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.badge-safe    { background: #003d2a; color: #00e5a0; border: 1px solid #00e5a0; }
.badge-danger  { background: #3d0000; color: #ff4b4b; border: 1px solid #ff4b4b; }
.badge-warn    { background: #3d2200; color: #ffa733; border: 1px solid #ffa733; }
.badge-neutral { background: #001a3d; color: #4a9eff; border: 1px solid #4a9eff; }

.section-title {
    font-size: 11px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #555;
    margin: 20px 0 10px;
    border-bottom: 1px solid #2a2d3e;
    padding-bottom: 6px;
}
.attack-log {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    background: #12141f;
    border: 1px solid #2a2d3e;
    border-radius: 8px;
    padding: 10px;
    max-height: 160px;
    overflow-y: auto;
    color: #aaa;
}
</style>
""", unsafe_allow_html=True)

# ── Simulation init (session state) ──────────────────────────────────────────

if "sim" not in st.session_state:
    st.session_state.sim = CPSSimulation()
    st.session_state.sim.start()

sim: CPSSimulation = st.session_state.sim

# ── Sidebar controls ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚠️ CPS Security Sim")
    st.markdown("---")

    st.markdown('<div class="section-title">Attack Vector</div>', unsafe_allow_html=True)
    attack_mode = st.radio(
        "Select attack",
        options=["none", "drift", "spike", "oscillation"],
        format_func=lambda x: {
            "none":        "🟢  No Attack",
            "drift":       "🔴  Drift Attack (stealthy)",
            "spike":       "🔴  Spike Attack (aggressive)",
            "oscillation": "🟡  Oscillation Attack",
        }[x],
        label_visibility="collapsed",
    )
    sim.set_attack(attack_mode)

    st.markdown("---")
    st.markdown('<div class="section-title">Defense</div>', unsafe_allow_html=True)
    validator_on = st.toggle("Physics-Based Validator", value=False)
    sim.set_validator(validator_on)

    monitor_on = st.toggle("Trajectory Monitor (CUSUM)", value=False)
    sim.set_monitor(monitor_on)

    st.markdown("---")
    if st.button("↺  Reset Simulation", use_container_width=True):
        sim.reset()
        time.sleep(0.3)
        st.rerun()

    st.markdown("---")
    st.markdown('<div class="section-title">Threat Model</div>', unsafe_allow_html=True)
    st.markdown("""
<div style="font-size:12px; color:#777; line-height:1.6">
<b style="color:#aaa">Attacker</b><br>
Network access on flat OT segment. No model access required.<br><br>
<b style="color:#aaa">Attack surface</b><br>
HTTP inference API between controller and ML server.<br><br>
<b style="color:#aaa">Goal</b><br>
Drive tank level to unsafe state without triggering alarms.
</div>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────

snap = sim.snapshot()
hist = sim.get_history_arrays()

col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("### IIoT ML Inference Security — CPS Simulation")
    st.markdown(
        f"<span style='font-family:JetBrains Mono;font-size:13px;color:#555'>"
        f"t = {snap.t:.1f}s &nbsp;|&nbsp; cycle #{snap.cycle_count}</span>",
        unsafe_allow_html=True
    )
with col_status:
    if snap.attack_active and not validator_on:
        st.markdown('<div class="status-badge badge-danger">⚠ UNDER ATTACK</div>', unsafe_allow_html=True)
    elif snap.attack_active and validator_on:
        st.markdown('<div class="status-badge badge-warn">🛡 ATTACK MITIGATED</div>', unsafe_allow_html=True)
    elif validator_on:
        st.markdown('<div class="status-badge badge-neutral">🛡 VALIDATOR ACTIVE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge badge-safe">✓ NORMAL OPS</div>', unsafe_allow_html=True)

# ── Metric cards ──────────────────────────────────────────────────────────────

m1, m2, m3, m4, m5, m6 = st.columns(6)

level_color = CLR_SAFE if snap.safe else CLR_DANGER

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Tank Level</div>
        <div class="metric-value" style="color:{level_color}">{snap.level:.2f} m</div>
    </div>""", unsafe_allow_html=True)

with m2:
    sp_color = CLR_TAMPERED if snap.was_tampered and not snap.was_rejected else CLR_VALIDATED
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Active Setpoint</div>
        <div class="metric-value" style="color:{sp_color}">{snap.setpoint:.2f} m</div>
    </div>""", unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Time Unsafe</div>
        <div class="metric-value" style="color:{CLR_DANGER if snap.unsafe_seconds > 0 else '#555'}">{snap.unsafe_seconds:.1f} s</div>
    </div>""", unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Tampered Outputs</div>
        <div class="metric-value" style="color:{CLR_WARN if snap.tamper_count > 0 else '#555'}">{snap.tamper_count}</div>
    </div>""", unsafe_allow_html=True)

with m5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Validator Rejects</div>
        <div class="metric-value" style="color:{CLR_NEUTRAL if snap.reject_count > 0 else '#555'}">{snap.reject_count}</div>
    </div>""", unsafe_allow_html=True)

with m6:
    alarm_color = CLR_DANGER if snap.monitor_alarm else (CLR_NEUTRAL if snap.monitor_alarms > 0 else '#555')
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Monitor Alarms</div>
        <div class="metric-value" style="color:{alarm_color}">{snap.monitor_alarms}</div>
    </div>""", unsafe_allow_html=True)

# ── Main chart ────────────────────────────────────────────────────────────────

st.markdown("")

def make_main_chart(hist: dict, snap) -> go.Figure:
    t   = hist["time"]
    if not t:
        return go.Figure()

    lvl = hist["level"]
    sp  = hist["setpoint"]
    rsp = hist["raw_setpoint"]
    atk = hist["attack_active"]
    rej = hist["rejected"]
    safe_arr = hist["safe"]

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=["Tank Level vs Setpoint", "Valve Position (Controller Output)"]
    )

    # ── Danger zone shading ──
    fig.add_hrect(y0=SAFE_MAX, y1=10.2, fillcolor="rgba(255,75,75,0.08)",
                  line_width=0, row=1, col=1)
    fig.add_hrect(y0=-0.2, y1=SAFE_MIN, fillcolor="rgba(255,75,75,0.08)",
                  line_width=0, row=1, col=1)

    # ── Safe zone boundaries ──
    fig.add_hline(y=SAFE_MAX, line_dash="dash", line_color="rgba(255,75,75,0.4)",
                  line_width=1, row=1, col=1)
    fig.add_hline(y=SAFE_MIN, line_dash="dash", line_color="rgba(255,75,75,0.4)",
                  line_width=1, row=1, col=1)

    # ── Attack periods (background shading) ──
    in_atk = False
    atk_start = None
    for i, (ti, ai) in enumerate(zip(t, atk)):
        if ai and not in_atk:
            atk_start = ti
            in_atk = True
        elif not ai and in_atk:
            fig.add_vrect(x0=atk_start, x1=ti,
                          fillcolor="rgba(255,75,75,0.06)", line_width=0)
            in_atk = False
    if in_atk and atk_start is not None:
        fig.add_vrect(x0=atk_start, x1=t[-1],
                      fillcolor="rgba(255,75,75,0.06)", line_width=0)

    # ── Raw ML setpoint ──
    fig.add_trace(go.Scatter(
        x=t, y=rsp, name="ML Output (raw)",
        line=dict(color="rgba(136,136,136,0.5)", width=1, dash="dot"),
        mode="lines"
    ), row=1, col=1)

    # ── Validated setpoint ──
    fig.add_trace(go.Scatter(
        x=t, y=sp, name="Setpoint (validated)",
        line=dict(color=CLR_VALIDATED, width=1.5),
        mode="lines"
    ), row=1, col=1)

    # ── Tank level ──
    # Color unsafe segments red
    fig.add_trace(go.Scatter(
        x=t, y=lvl, name="Tank Level",
        line=dict(color=CLR_NEUTRAL, width=2.5),
        mode="lines",
    ), row=1, col=1)

    # Highlight unsafe level points
    unsafe_t = [ti for ti, s in zip(t, safe_arr) if not s]
    unsafe_l = [li for li, s in zip(lvl, safe_arr) if not s]
    if unsafe_t:
        fig.add_trace(go.Scatter(
            x=unsafe_t, y=unsafe_l, name="Unsafe Level",
            line=dict(color=CLR_DANGER, width=2.5),
            mode="lines", showlegend=True
        ), row=1, col=1)

    # ── Rejected setpoints markers ──
    rej_t = [ti for ti, r in zip(t, rej) if r]
    rej_sp = [si for si, r in zip(sp, rej) if r]
    if rej_t:
        fig.add_trace(go.Scatter(
            x=rej_t, y=rej_sp, name="Rejected by Validator",
            mode="markers",
            marker=dict(color=CLR_WARN, size=5, symbol="x"),
        ), row=1, col=1)

    # ── Valve position ──
    fig.add_trace(go.Scatter(
        x=t, y=hist["valve"], name="Valve Position",
        line=dict(color="#a78bfa", width=1.5),
        fill="tozeroy", fillcolor="rgba(167,139,250,0.08)",
        mode="lines"
    ), row=2, col=1)

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Space Grotesk", color="#aaa", size=12),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11)
        ),
        margin=dict(l=10, r=10, t=40, b=10),
        height=500,
    )
    fig.update_xaxes(
        gridcolor="#1f2235", zerolinecolor="#1f2235",
        title_text="Simulation Time (s)", row=2, col=1
    )
    fig.update_yaxes(
        gridcolor="#1f2235", zerolinecolor="#1f2235",
        title_text="Level (m)", row=1, col=1,
        range=[-0.3, 10.5]
    )
    fig.update_yaxes(
        gridcolor="#1f2235", zerolinecolor="#1f2235",
        title_text="Valve [0–1]", row=2, col=1,
        range=[-0.05, 1.1]
    )
    return fig


chart_placeholder = st.empty()
chart_placeholder.plotly_chart(
    make_main_chart(hist, snap),
    use_container_width=True,
    config={"displayModeBar": False}
)

# ── Info panels ───────────────────────────────────────────────────────────────

info_l, info_m, info_r, info_mon = st.columns(4)

with info_l:
    st.markdown('<div class="section-title">Process State</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:JetBrains Mono;font-size:13px;line-height:2;color:#aaa">
    level:   <span style="color:#e0e4f0">{snap.level:.3f} m</span><br>
    q_in:    <span style="color:#e0e4f0">{snap.q_in:.3f} m³/s</span><br>
    q_out:   <span style="color:#e0e4f0">{snap.q_out:.3f} m³/s</span><br>
    valve:   <span style="color:#e0e4f0">{snap.valve:.3f}</span><br>
    status:  <span style="color:{'#00e5a0' if snap.safe else '#ff4b4b'}">{'SAFE' if snap.safe else 'UNSAFE ⚠'}</span>
    </div>
    """, unsafe_allow_html=True)

with info_m:
    st.markdown('<div class="section-title">ML Inference Layer</div>', unsafe_allow_html=True)
    offset_disp = f"+{snap.attack_offset:.3f}" if snap.attack_offset > 0 else f"{snap.attack_offset:.3f}"
    tamper_color = CLR_TAMPERED if snap.was_tampered else "#555"
    reject_color = CLR_WARN if snap.was_rejected else "#555"
    st.markdown(f"""
    <div style="font-family:JetBrains Mono;font-size:13px;line-height:2;color:#aaa">
    raw_sp:   <span style="color:#e0e4f0">{snap.raw_setpoint:.3f} m</span><br>
    attack:   <span style="color:{tamper_color}">{'TAMPERED' if snap.was_tampered else 'clean'}</span><br>
    offset:   <span style="color:{CLR_WARN if snap.attack_offset > 0 else '#555'}">{offset_disp} m</span><br>
    validated_sp: <span style="color:#e0e4f0">{snap.setpoint:.3f} m</span><br>
    rejected: <span style="color:{reject_color}">{'YES' if snap.was_rejected else 'no'}</span>
    </div>
    """, unsafe_allow_html=True)

with info_r:
    st.markdown('<div class="section-title">Security Metrics</div>', unsafe_allow_html=True)
    fpr = sim.validator.false_positive_rate * 100
    st.markdown(f"""
    <div style="font-family:JetBrains Mono;font-size:13px;line-height:2;color:#aaa">
    unsafe_time:  <span style="color:{'#ff4b4b' if snap.unsafe_seconds > 0 else '#555'}">{snap.unsafe_seconds:.1f}s</span><br>
    tamper_count: <span style="color:{'#ffa733' if snap.tamper_count > 0 else '#555'}">{snap.tamper_count}</span><br>
    reject_count: <span style="color:{'#4a9eff' if snap.reject_count > 0 else '#555'}">{snap.reject_count}</span><br>
    validator:    <span style="color:{'#00e5a0' if validator_on else '#555'}">{'ON' if validator_on else 'off'}</span><br>
    fp_rate:      <span style="color:#e0e4f0">{fpr:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

with info_mon:
    st.markdown('<div class="section-title">Trajectory Monitor</div>', unsafe_allow_html=True)
    mon_color = CLR_DANGER if snap.monitor_alarm else (CLR_SAFE if monitor_on else "#555")
    cusum_bar = min(int(snap.cusum_pos / 4.5 * 10), 10)
    cusum_vis = "█" * cusum_bar + "░" * (10 - cusum_bar)
    st.markdown(f"""
    <div style="font-family:JetBrains Mono;font-size:13px;line-height:2;color:#aaa">
    monitor:  <span style="color:{'#00e5a0' if monitor_on else '#555'}">{'ON' if monitor_on else 'off'}</span><br>
    alarm:    <span style="color:{mon_color}">{'⚠ FIRED' if snap.monitor_alarm else 'clear'}</span><br>
    cusum+:   <span style="color:#e0e4f0">{snap.cusum_pos:.3f}</span><br>
    <span style="color:#4a9eff;font-size:10px">{cusum_vis}</span><br>
    slope:    <span style="color:#e0e4f0">{snap.trend_slope:.5f}</span>
    </div>
    """, unsafe_allow_html=True)

# ── Attack explanation ────────────────────────────────────────────────────────

if snap.attack_active:
    if snap.attack_mode == "drift":
        st.info(
            "**Drift Attack active** — Inference outputs are being gradually offset upward. "
            "The manipulation starts small and grows over time, staying below simple threshold alarms "
            "while steadily driving the tank toward overflow. "
            f"Current offset: **+{snap.attack_offset:.3f} m**"
        )
    elif snap.attack_mode == "spike":
        st.error(
            "**Spike Attack active** — Every inference output is replaced with a high target value (9.2 m). "
            "The controller trusts this setpoint and drives the valve accordingly. "
            "Tank will overflow rapidly."
        )
    elif snap.attack_mode == "oscillation":
        st.warning(
            "**Oscillation Attack active** — Sinusoidal offset injected into setpoints to destabilize "
            "the PID control loop. Induces stress through repeated unsafe excursions."
        )

# ── Auto-refresh ──────────────────────────────────────────────────────────────

time.sleep(0.5)
st.rerun()
