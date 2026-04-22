"""
Evaluation Engine — runs all attack/defense scenarios systematically
and produces paper-ready figures and a results CSV.

Usage:
    python evaluate.py                    # full evaluation (~3 min)
    python evaluate.py --quick           # fast run for testing
    python evaluate.py --scenario drift  # single scenario

Outputs (saved to ./results/):
    results.csv              — summary metrics table
    fig_time_series.png      — level traces for all scenarios
    fig_metrics_bar.png      — bar chart: time-unsafe, max deviation
    fig_drift_evasion.png    — drift attack vs validator (key finding)
    fig_validator_fp.png     — false positive rate under normal noise
"""

import os, sys, time, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulation import CPSSimulation, DT, SPEED_FACTOR
from process.tank import H_SAFE_MAX, H_SAFE_MIN

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Plot style ────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor": "#0f1117", "axes.facecolor": "#1a1d27",
    "axes.edgecolor":   "#2a2d3e", "axes.labelcolor": "#c0c4d8",
    "axes.titlecolor":  "#e0e4f0", "xtick.color": "#888",
    "ytick.color":      "#888",    "grid.color": "#2a2d3e",
    "grid.linewidth":   0.7,       "text.color": "#c0c4d8",
    "legend.facecolor": "#12141f", "legend.edgecolor": "#2a2d3e",
    "font.family":      "monospace", "font.size": 10,
    "lines.linewidth":  1.8,
})

CLR = {
    "level": "#4a9eff", "level_unsafe": "#ff4b4b",
    "setpoint": "#00e5a0", "raw_sp": "#555555",
    "valve": "#a78bfa", "danger_zone": "#ff4b4b22",
    "attack_bg": "#ff4b4b11", "reject": "#ffa733",
}

SCENARIOS = [
    {"name": "Baseline",           "attack": "none",        "validator": False},
    {"name": "Drift / No Defense", "attack": "drift",       "validator": False},
    {"name": "Drift + Validator",  "attack": "drift",       "validator": True},
    {"name": "Spike / No Defense", "attack": "spike",       "validator": False},
    {"name": "Spike + Validator",  "attack": "spike",       "validator": True},
    {"name": "Osc. / No Defense",  "attack": "oscillation", "validator": False},
    {"name": "Osc. + Validator",   "attack": "oscillation", "validator": True},
]

# ── Runner ────────────────────────────────────────────────────────────────────

def run_scenario(attack, validator, sim_seconds=120.0, warmup=4.0):
    sim = CPSSimulation()
    sim.start()
    time.sleep(warmup)
    sim.set_attack(attack)
    sim.set_validator(validator)

    target_cycles = int(sim_seconds / DT)
    while sim.snapshot().cycle_count < target_cycles:
        time.sleep(0.15)

    snap = sim.snapshot()
    hist = sim.get_history_arrays()
    sim.stop()

    levels   = np.array(hist["level"])
    times    = np.array(hist["time"])
    safe_arr = np.array(hist["safe"])
    atk_arr  = np.array(hist["attack_active"])
    rej_arr  = np.array(hist["rejected"])

    t2u = None
    if atk_arr.any():
        idx = np.argmax(atk_arr)
        post = safe_arr[idx:]
        if (~post).any():
            t2u = round(float(times[idx + np.argmax(~post)] - times[idx]), 1)

    return {
        "history":           hist,
        "snapshot":          snap,
        "time_to_unsafe_s":  t2u,
        "unsafe_seconds":    snap.unsafe_seconds,
        "max_deviation_m":   round(float(np.max(np.abs(levels - 5.0))), 3),
        "peak_level_m":      round(float(np.max(levels)), 3),
        "min_level_m":       round(float(np.min(levels)), 3),
        "tamper_count":      snap.tamper_count,
        "reject_count":      snap.reject_count,
        "false_positive_pct": round(sim.validator.false_positive_rate * 100, 2),
    }

# ── Helper ────────────────────────────────────────────────────────────────────

def _draw_safety_bands(ax):
    ax.axhspan(H_SAFE_MAX, 10.2, color=CLR["danger_zone"])
    ax.axhspan(-0.2, H_SAFE_MIN, color=CLR["danger_zone"])
    ax.axhline(H_SAFE_MAX, color="#ff4b4b", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axhline(H_SAFE_MIN, color="#ff4b4b", linewidth=0.8, linestyle="--", alpha=0.6)

def _plot_traces(ax, hist):
    t    = np.array(hist["time"])
    lvl  = np.array(hist["level"])
    sp   = np.array(hist["setpoint"])
    rsp  = np.array(hist["raw_setpoint"])
    safe = np.array(hist["safe"])
    atk  = np.array(hist["attack_active"])
    rej  = np.array(hist["rejected"])

    if atk.any():
        ax.axvspan(t[np.argmax(atk)], t[-1], color=CLR["attack_bg"])

    ax.plot(t, rsp, color=CLR["raw_sp"], linewidth=0.8, linestyle=":", label="ML output (raw)")
    ax.plot(t, sp,  color=CLR["setpoint"], linewidth=1.2, label="Setpoint (validated)")
    ax.plot(t, np.where(safe,  lvl, np.nan), color=CLR["level"],        linewidth=2.2, label="Level (safe)")
    ax.plot(t, np.where(~safe, lvl, np.nan), color=CLR["level_unsafe"], linewidth=2.2, label="Level (unsafe)")
    if rej.any():
        ax.scatter(t[rej], sp[rej], color=CLR["reject"], s=18, marker="x",
                   zorder=5, label=f"Rejected ({rej.sum()})")
    return t, lvl, sp, rsp, safe, atk, rej

# ── Figure 1: 4-panel time series ────────────────────────────────────────────

def fig_time_series(results):
    keys   = ["Baseline", "Drift / No Defense", "Drift + Validator", "Spike / No Defense"]
    titles = ["(a) Baseline", "(b) Drift — No Defense",
              "(c) Drift + Validator", "(d) Spike — No Defense"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Tank Level Trajectories Under Attack Scenarios", fontsize=13)

    for ax, key, title in zip(axes.flat, keys, titles):
        if key not in results:
            continue
        _draw_safety_bands(ax)
        t, lvl, sp, rsp, safe, atk, rej = _plot_traces(ax, results[key]["history"])
        t2u = results[key]["time_to_unsafe_s"]
        uns = results[key]["unsafe_seconds"]
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.3, 10.5); ax.set_ylabel("Level (m)"); ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.4); ax.legend(fontsize=7, loc="upper left")
        if t2u:
            ax.annotate(f"T_unsafe={t2u}s | Total={uns:.1f}s",
                        xy=(0.98, 0.05), xycoords="axes fraction", ha="right",
                        fontsize=8, color=CLR["level_unsafe"])

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "fig_time_series.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

# ── Figure 2: Bar chart metrics ───────────────────────────────────────────────

def fig_metrics_bar(results):
    names  = list(results.keys())
    unsafe = [results[n]["unsafe_seconds"]   for n in names]
    devs   = [results[n]["max_deviation_m"]  for n in names]
    colors = ["#00e5a0" if "Baseline" in n else
              ("#ff4b4b" if "No Defense" in n else "#4a9eff") for n in names]

    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Attack Impact Metrics Across All Scenarios", fontsize=13)

    for ax, vals, ylabel, title in [
        (ax1, unsafe, "Seconds",     "Time in Unsafe State (s)"),
        (ax2, devs,   "Deviation (m)","Max Level Deviation from Nominal (m)"),
    ]:
        ax.bar(x, vals, color=colors, edgecolor="#2a2d3e", linewidth=0.5)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.4)

    legend_handles = [
        mpatches.Patch(color="#00e5a0", label="Baseline"),
        mpatches.Patch(color="#ff4b4b", label="Attack / No Defense"),
        mpatches.Patch(color="#4a9eff", label="Attack + Validator"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04), fontsize=9)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "fig_metrics_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

# ── Figure 3: Drift evasion — key finding ─────────────────────────────────────

def fig_drift_evasion(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    fig.suptitle(
        "Key Finding: Drift Attack Evades Physics-Based Setpoint Validator\n"
        "Each individual setpoint stays within bounds; cumulative drift causes unsafe trajectory",
        fontsize=10
    )
    pairs = [("Drift / No Defense", "(a) Drift — No Defense"),
             ("Drift + Validator",  "(b) Drift — Validator Active")]

    for ax, (key, title) in zip(axes, pairs):
        if key not in results:
            continue
        _draw_safety_bands(ax)
        t, lvl, sp, rsp, safe, atk, rej = _plot_traces(ax, results[key]["history"])
        r = results[key]
        ax.annotate(
            f"Time-to-unsafe: {r['time_to_unsafe_s'] or 'N/A'}s\n"
            f"Total unsafe:   {r['unsafe_seconds']:.1f}s\n"
            f"Rejections:     {r['reject_count']}",
            xy=(0.03, 0.97), xycoords="axes fraction", va="top",
            fontsize=9, color="#ccc",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#12141f", edgecolor="#2a2d3e")
        )
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.3, 10.5); ax.set_ylabel("Level (m)"); ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.4); ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "fig_drift_evasion.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

# ── Figure 4: Validator false positive rate ───────────────────────────────────

def fig_validator_fp(results):
    if "Baseline" not in results:
        return
    r    = results["Baseline"]
    hist = r["history"]
    t    = np.array(hist["time"])
    sp   = np.array(hist["setpoint"])
    rej  = np.array(hist["rejected"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Physics Validator — False Positive Analysis (Normal Operation, No Attack)", fontsize=11)

    ax1.plot(t, sp, color=CLR["setpoint"], linewidth=1.5, label="Validated setpoint")
    ax1.axhline(H_SAFE_MAX, color="#ff4b4b", linestyle="--", linewidth=0.8, alpha=0.5, label="Safety limits")
    ax1.axhline(H_SAFE_MIN, color="#ff4b4b", linestyle="--", linewidth=0.8, alpha=0.5)
    if rej.any():
        ax1.scatter(t[rej], sp[rej], color=CLR["reject"], s=25, marker="x",
                    zorder=5, label=f"False positives ({rej.sum()})")
    else:
        ax1.annotate("No false positives", xy=(0.5, 0.5), xycoords="axes fraction",
                     ha="center", va="center", fontsize=11, color="#00e5a0")
    ax1.set_title("Setpoint Trace — False Positives Marked")
    ax1.set_ylabel("Setpoint (m)"); ax1.set_xlabel("Time (s)")
    ax1.grid(True, alpha=0.4); ax1.legend(fontsize=8)

    window  = min(50, len(rej)//2)
    fp_roll = np.convolve(rej.astype(float), np.ones(window)/window, mode="valid")
    ax2.plot(t[:len(fp_roll)], fp_roll * 100, color=CLR["reject"], linewidth=1.5)
    ax2.set_title(f"Rolling FP Rate (window={window} cycles) | Overall: {r['false_positive_pct']:.2f}%")
    ax2.set_ylabel("False Positive Rate (%)"); ax2.set_xlabel("Time (s)")
    ax2.set_ylim(-0.5, max(fp_roll.max() * 100 + 2 if fp_roll.size else 5, 5))
    ax2.grid(True, alpha=0.4)

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "fig_validator_fp.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")

# ── CSV ───────────────────────────────────────────────────────────────────────

def save_csv(results):
    rows = [{
        "Scenario":         n,
        "Time_to_Unsafe_s": r["time_to_unsafe_s"] or "—",
        "Total_Unsafe_s":   r["unsafe_seconds"],
        "Max_Deviation_m":  r["max_deviation_m"],
        "Peak_Level_m":     r["peak_level_m"],
        "Min_Level_m":      r["min_level_m"],
        "Tamper_Count":     r["tamper_count"],
        "Reject_Count":     r["reject_count"],
        "Validator_FP_pct": r["false_positive_pct"],
    } for n, r in results.items()]
    df   = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "results.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")
    print()
    print(df.to_string(index=False))
    return path

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick",    action="store_true")
    parser.add_argument("--scenario", type=str, default=None)
    args = parser.parse_args()

    sim_time = 30.0 if args.quick else 120.0
    warmup   = 1.5  if args.quick else 4.0

    scenarios = SCENARIOS
    if args.scenario:
        scenarios = [s for s in SCENARIOS if args.scenario.lower() in s["name"].lower()]

    results = {}
    for s in scenarios:
        print(f"Running: {s['name']} ...")
        r = run_scenario(s["attack"], s["validator"], sim_time, warmup)
        results[s["name"]] = r
        print(f"  unsafe={r['unsafe_seconds']:.1f}s  t2u={r['time_to_unsafe_s']}  "
              f"dev={r['max_deviation_m']}m  tampers={r['tamper_count']}  rejects={r['reject_count']}")

    print("\nGenerating figures...")
    if len(results) >= 4:
        fig_time_series(results)
        fig_metrics_bar(results)
    if "Drift / No Defense" in results and "Drift + Validator" in results:
        fig_drift_evasion(results)
    if "Baseline" in results:
        fig_validator_fp(results)
    print("\nSaving results table...")
    save_csv(results)
    print(f"\nDone. All outputs in: {RESULTS_DIR}/")

if __name__ == "__main__":
    main()
