from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.collections import LineCollection
from engine.core import AtheraEngine


SWEEP_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sensitivity")


def render_figure(fig, enabled=True):
    """Render a Matplotlib figure and release it even if rendering fails."""
    try:
        if enabled:
            st.pyplot(fig)
    finally:
        plt.close(fig)


@st.fragment(run_every="1s")
def poll_sweep_progress():
    future = st.session_state.get("sweep_future")
    if future is None:
        return
    if future.done():
        try:
            st.session_state.sweep_results = future.result()
            st.session_state.sweep_results_key = st.session_state.sweep_job_key
            st.session_state.sweep_error = None
        except Exception as exc:
            st.session_state.sweep_error = str(exc)
            st.session_state.sweep_error_key = st.session_state.sweep_job_key
        st.session_state.sweep_future = None
        st.rerun()

    progress = st.session_state.sweep_progress
    completed = progress["completed"]
    total = progress["total"]
    st.progress(completed / total)
    current = progress.get("current")
    if current is not None:
        st.caption(
            f"Sensitivity sweep: {completed} of {total} parameter values complete; "
            f"working on point {current}."
        )
    else:
        st.caption(f"Sensitivity sweep: {completed} of {total} parameter values complete.")


# ── Cached simulation runners ─────────────────────────────────────────────────

@st.cache_data
def run_monte_carlo(
    alpha_base, gamma, k, H_min, H_max,
    scenario_mode, T, n_runs,
    enable_fatigue, enable_memory, enable_hysteresis, base_seed,
):
    H_traces, Phi_traces, regime_traces, collapse_onsets = [], [], [], []

    for i in range(n_runs):
        eng = AtheraEngine(
            alpha_base=alpha_base, gamma=gamma, k=k,
            H_min=H_min, H_max=H_max,
            seed=base_seed + i,
        )
        H_run, Phi_run, regime_run, collapsed_at = [], [], [], None

        for t in range(T):
            P = eng.generate_pressure(t, mode=scenario_mode)
            state = eng.compute_step(
                P,
                enable_fatigue=enable_fatigue,
                enable_memory=enable_memory,
                enable_hysteresis=enable_hysteresis,
            )
            H_run.append(state["H"])
            Phi_run.append(state["Phi_s"])
            regime_run.append(state["regime"])
            if collapsed_at is None and state["regime"] == "COLLAPSED":
                collapsed_at = t

        H_traces.append(H_run)
        Phi_traces.append(Phi_run)
        regime_traces.append(regime_run)
        collapse_onsets.append(collapsed_at)

    return {
        "H_traces":       np.array(H_traces),
        "Phi_traces":     np.array(Phi_traces),
        "regime_traces":  regime_traces,
        "collapse_onsets": collapse_onsets,
    }


SWEEP_PARAMS = {
    "α — Base Coherence":        {"key": "α",     "min": 0.01, "max": 0.30},
    "γ — Innovation Capacity":   {"key": "γ",     "min": 0.01, "max": 0.40},
    "k — Structural Resilience": {"key": "k",     "min": 0.10, "max": 1.00},
    "H_max — Entropy Ceiling":   {"key": "H_max", "min": 0.80, "max": 3.00},
    "H_min — Entropy Floor":     {"key": "H_min", "min": 0.00, "max": 0.10},
}


@lru_cache(maxsize=128)
def run_sensitivity_point(
    param_key, val,
    alpha_base, gamma, k, H_min, H_max,
    scenario_mode, T, n_runs_per_point,
    enable_fatigue, enable_memory, enable_hysteresis, base_seed,
):
    a = val if param_key == "α" else alpha_base
    g = val if param_key == "γ" else gamma
    kk = val if param_key == "k" else k
    hmin = val if param_key == "H_min" else H_min
    hmax = val if param_key == "H_max" else H_max

    # Guard: H_min must be < H_max.
    if hmin >= hmax:
        hmin = max(0.0, hmax - 0.01)

    collapse_onsets = []
    for i in range(n_runs_per_point):
        eng = AtheraEngine(
            alpha_base=a, gamma=g, k=kk,
            H_min=hmin, H_max=hmax,
            seed=base_seed + i,
        )
        collapsed_at = None
        for t in range(T):
            P = eng.generate_pressure(t, mode=scenario_mode)
            state = eng.compute_step(
                P,
                enable_fatigue=enable_fatigue,
                enable_memory=enable_memory,
                enable_hysteresis=enable_hysteresis,
            )
            if collapsed_at is None and state["regime"] == "COLLAPSED":
                collapsed_at = t
        collapse_onsets.append(collapsed_at)

    n_col = sum(o is not None for o in collapse_onsets)
    valid = [o for o in collapse_onsets if o is not None]
    survival = [
        sum(1 for o in collapse_onsets if o is None or o > t) / n_runs_per_point
        for t in range(T)
    ]
    return {
        "val": float(val),
        "collapse_prob": n_col / n_runs_per_point,
        "median_onset": float(np.median(valid)) if valid else None,
        "survival": survival,
    }


def run_sensitivity_sweep(
    param_key, param_values_tuple,
    alpha_base, gamma, k, H_min, H_max,
    scenario_mode, T, n_runs_per_point,
    enable_fatigue, enable_memory, enable_hysteresis, base_seed,
    progress_callback=None,
):
    sweep_results = []
    for index, value in enumerate(param_values_tuple, start=1):
        if progress_callback:
            progress_callback(index - 1, len(param_values_tuple), index)
        sweep_results.append(run_sensitivity_point(
            param_key, value,
            alpha_base, gamma, k, H_min, H_max,
            scenario_mode, T, n_runs_per_point,
            enable_fatigue, enable_memory, enable_hysteresis, base_seed,
        ))
        if progress_callback:
            progress_callback(index, len(param_values_tuple), None)
    return sweep_results


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="AEDRON–ATHERA Research Platform", layout="wide")

EXPERIMENT_PRESETS = {
    "exp-01": {"structural_resilience": 0.80},
    "exp-02": {"alpha_base": 0.18},
    "exp-03": {"gamma": 0.28, "scenario_mode": "Volatile (Sine + Noise)"},
    "exp-04": {"enable_fatigue": False},
    "exp-05": {"scenario_mode": "Shock Event"},
    "exp-06": {"h_max": 2.25},
    "exp-07": {"enable_hysteresis": False},
    "exp-08": {"mc_run_count": 200},
    "exp-09": {
        "scenario_mode": "Crisis Wave",
        "sweep_parameter": "k — Structural Resilience",
    },
}

DEFAULT_WIDGET_STATE = {
    "alpha_base": 0.08,
    "gamma": 0.12,
    "structural_resilience": 0.5,
    "h_max": 1.50,
    "h_min": 0.01,
    "enable_fatigue": True,
    "enable_memory": True,
    "enable_hysteresis": True,
    "scenario_mode": "Volatile (Sine + Noise)",
    "time_horizon": 200,
    "mc_run_count": 100,
    "sweep_parameter": "α — Base Coherence",
    "sweep_grid_points": 10,
    "sweep_runs_per_point": 50,
}
for state_key, state_value in DEFAULT_WIDGET_STATE.items():
    st.session_state.setdefault(state_key, state_value)

preset_id = st.query_params.get("preset")
if preset_id in EXPERIMENT_PRESETS:
    for state_key, state_value in EXPERIMENT_PRESETS[preset_id].items():
        st.session_state[state_key] = state_value
    del st.query_params["preset"]

st.title("🛡️ AEDRON–ATHERA Computational Research Platform")
if preset_id in EXPERIMENT_PRESETS:
    st.info(
        f"Experiment {preset_id.removeprefix('exp-')} preset loaded. "
        "Review the sidebar settings, then open the relevant analysis tab."
    )
st.subheader("Interactive Laboratory for Organizational Dynamics")
st.caption(
    "Read the [public research guide, experiment ideas, and model reference](/) "
    "for a crawlable overview of the platform."
)

st.markdown("""
Explore how coherence, entropy, structural resilience, fatigue, recovery dynamics, and adaptive
capacity shape the evolution of organizations across complex environments through computational
simulation and systems dynamics.
""")

st.info("""
This platform provides an open computational research environment for exploring organizational
coherence, entropy regulation, structural resilience, fatigue accumulation, recovery dynamics,
and phase transitions in complex adaptive systems.

The objective is not to predict the future of a specific organization, but to support hypothesis
exploration, model refinement, and eventual empirical calibration.
""")

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_guide, tab_sim, tab_mc, tab_sens, tab_model = st.tabs([
    "📘 Research Guide",
    "🧪 Simulation Lab",
    "🎲 Monte Carlo",
    "📊 Sensitivity",
    "🧬 Model Reference",
], on_change="rerun")

# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.header("System Parameters")

alpha_base = st.sidebar.slider("Base Coherence (α) — Damping Capacity",        0.01, 0.30, key="alpha_base")
gamma      = st.sidebar.slider("Innovation Capacity (γ) — Adaptive Openness",  0.01, 0.40, key="gamma")
k          = st.sidebar.slider("Structural Resilience (k) — Critical Threshold", 0.1, 1.0, key="structural_resilience")

H_max = st.sidebar.slider(
    "Entropy Ceiling (H_max) — Maximum Saturation",
    0.80, 3.00, step=0.05,
    help="Maximum entropy the system can reach before saturation.",
    key="h_max",
)

H_min = st.sidebar.slider(
    "Entropy Floor (H_min) — Irreducible Disorder",
    0.00, 0.10, step=0.005,
    help="Minimum entropy floor. Reflects irreducible organisational disorder "
         "even under ideal conditions. Symmetric with basal_entropy.",
    key="h_min",
)

st.sidebar.header("Dynamic Effects")

enable_fatigue    = st.sidebar.checkbox("Enable fatigue accumulation", key="enable_fatigue")
enable_memory     = st.sidebar.checkbox("Enable delayed feedback / memory", key="enable_memory")
enable_hysteresis = st.sidebar.checkbox("Enable hysteresis", key="enable_hysteresis")

seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)

st.sidebar.header("Experimental Scenario")

scenario_mode = st.sidebar.selectbox(
    "Exogenous Pressure Model (P)",
    [
        "Volatile (Sine + Noise)",
        "Pure Noise (Titanic)",
        "Stable Pressure",
        "Shock Event",
        "Crisis Wave",
        "Regulatory Disruption",
        "Recovery Cycle",
    ],
    key="scenario_mode",
)

T = st.sidebar.slider("Time Horizon (T)", 50, 500, key="time_horizon")

# ── Single-run simulation ─────────────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=32)
def run_single_simulation(
    alpha_base, gamma, k, H_min, H_max, scenario_mode, T, seed,
    enable_fatigue, enable_memory, enable_hysteresis,
):
    engine = AtheraEngine(
        alpha_base=alpha_base,
        gamma=gamma,
        k=k,
        H_min=H_min,
        H_max=H_max,
        seed=int(seed),
    )

    histories = [[] for _ in range(18)]
    for t in range(T):
        pressure = engine.generate_pressure(t, mode=scenario_mode)
        state = engine.compute_step(
            pressure,
            enable_fatigue=enable_fatigue,
            enable_memory=enable_memory,
            enable_hysteresis=enable_hysteresis,
        )
        values = (
            state["H"], state["Phi_s"], state["P"], state["rupture"],
            state["alpha_eff"], state["stress_load"],
            state["resilience_threshold"], state["entropy_generation"],
            state["coherence_recovery"], state["fatigue"],
            state["adaptive_capacity"], state["resilience_margin"],
            state["recovery_velocity"], state["regime"],
            state["delayed_pressure"], state["delayed_entropy"],
            state["saturation_reached"], state["hysteresis_accumulator"],
        )
        for history, value in zip(histories, values):
            history.append(value)
    return tuple(histories)


if tab_sim.open:
    (H_hist, Phi_hist, P_hist, breaks,
     alpha_eff_hist, stress_load_hist, threshold_hist,
     entropy_generation_hist, coherence_recovery_hist,
     fatigue_hist, adaptive_capacity_hist,
     resilience_margin_hist, recovery_velocity_hist,
     regime_hist, delayed_pressure_hist, delayed_entropy_hist,
     saturation_events, hysteresis_hist) = run_single_simulation(
        alpha_base, gamma, k, H_min, H_max, scenario_mode, T, int(seed),
        enable_fatigue, enable_memory, enable_hysteresis,
    )
else:
    # Hidden tabs are rendered by Streamlit too; provide inert series so their
    # layout code stays safe without running the simulation or rendering charts.
    (H_hist, Phi_hist, P_hist, breaks,
     alpha_eff_hist, stress_load_hist, threshold_hist,
     entropy_generation_hist, coherence_recovery_hist,
     fatigue_hist, adaptive_capacity_hist,
     resilience_margin_hist, recovery_velocity_hist,
     regime_hist, delayed_pressure_hist, delayed_entropy_hist,
     saturation_events, hysteresis_hist) = (
        [0.1] * T, [1.0] * T, [0.0] * T, [False] * T,
        [alpha_base] * T, [0.0] * T, [k] * T,
        [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T,
        [k] * T, [0.0] * T, ["STABLE"] * T, [0.0] * T,
        [0.0] * T, [False] * T, [0.0] * T,
    )


# ── Shared annotation helpers ─────────────────────────────────────────────────

def annotate_regime_transitions(ax, regime_hist, alpha=0.18):
    collapse_start = None
    for i, r in enumerate(regime_hist):
        if r == "COLLAPSED" and collapse_start is None:
            collapse_start = i
        elif r != "COLLAPSED" and collapse_start is not None:
            ax.axvspan(collapse_start, i, color="red", alpha=alpha, zorder=0)
            collapse_start = None
    if collapse_start is not None:
        ax.axvspan(collapse_start, len(regime_hist), color="red", alpha=alpha, zorder=0)


def annotate_saturation(ax, saturation_events, H_max):
    for i, s in enumerate(saturation_events):
        if s:
            ax.axvline(i, color="red", linestyle=":", linewidth=1.2, alpha=0.7,
                       label=f"H saturation (H_max={H_max:.2f})")
            break


# ── Tab 1: Research Guide ─────────────────────────────────────────────────────

with tab_guide:
    st.markdown("""
    ## Research Guide

    AEDRON–ATHERA is a computational research platform for exploring how organizations evolve
    under environmental pressure. The platform models organizations as dynamic systems where
    internal entropy, structural identity, fatigue, adaptive capacity, and resilience interact
    over time.

    ### How to use the platform

    1. Adjust the system parameters in the sidebar.
    2. Select an environmental pressure scenario.
    3. Observe how the system moves between stable, adaptive, critical, fracturing, and collapsed regimes.
    4. Compare the stress load against the resilience threshold.
    5. Use the phase-space chart to understand the trajectory of the system.
    6. Run Monte Carlo to separate stochastic noise from genuine parameter effects.
    7. Use the Sensitivity tab to find tipping points.

    ### What to look for

    - When entropy rises faster than coherence recovery, the system approaches instability.
    - When stress load exceeds resilience threshold, the system enters fracture.
    - When fatigue accumulates, recovery becomes slower — hysteresis drag compounds this
      proportionally to how deep and how long the system was in negative margin.
    - When resilience margin stays negative, the system remains outside its viability corridor.
    - Red shading on charts marks periods in COLLAPSED regime.
    - A dotted red vertical line marks the first tick where H reaches H_max.

    ### Suggested experiments

    **Experiment 1 — Structural resilience:** Increase `k`, observe whether rupture is delayed.

    **Experiment 2 — Coherence capacity:** Increase `α`, observe entropy absorption.

    **Experiment 3 — Adaptive openness:** Increase `γ` under volatile pressure.

    **Experiment 4 — Fatigue effect:** Disable fatigue and compare time to fracture.

    **Experiment 5 — Scenario comparison:** Compare `Stable Pressure`, `Shock Event`, and
    `Regulatory Disruption`.

    **Experiment 6 — Entropy ceiling:** Increase H_max; does higher saturation tolerance delay
    or merely postpone collapse?

    **Experiment 7 — Hysteresis depth:** Disable hysteresis; how quickly does the system
    recover after a fracture episode?

    **Experiment 8 — Monte Carlo:** Fix parameters, increase N runs, check whether collapse
    probability is driven by structure or noise.

    **Experiment 9 — Sensitivity sweep:** Sweep `k` across its range under `Crisis Wave`
    to find the tipping point where collapse probability crosses 50 %.
    """)


# ── Tab 2: Simulation Lab ─────────────────────────────────────────────────────

with tab_sim:
    rupture_points  = sum(breaks)
    rupture_ratio   = rupture_points / T if T else 0
    current_regime  = regime_hist[-1] if regime_hist else "UNKNOWN"
    current_margin  = resilience_margin_hist[-1] if resilience_margin_hist else 0
    current_fatigue = fatigue_hist[-1] if fatigue_hist else 0
    collapse_onset  = next((i for i, r in enumerate(regime_hist) if r == "COLLAPSED"), None)

    regime_labels = {
        "COLLAPSED":  ("COLLAPSED",  "Systemic collapse — irreversible"),
        "FRACTURING": ("FRACTURING", "Active fracture zone"),
        "CRITICAL":   ("CRITICAL",   "Near rupture boundary"),
        "RECOVERY":   ("RECOVERY",   "Entropy reduction detected"),
        "STABLE":     ("STABLE",     "System in resilient equilibrium"),
    }
    survival_status, survival_delta = regime_labels.get(
        current_regime, ("ADAPTIVE", "System adapting under pressure")
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Current Regime", survival_status, survival_delta,
                  delta_color="inverse" if rupture_points > 0 else "normal")
    with c2:
        st.metric("Fracture Exposure", f"{rupture_ratio:.1%}", f"{rupture_points} ticks")
    with c3:
        st.metric("Resilience Margin", f"{current_margin:.3f}", "Threshold - Stress Load")
    with c4:
        collapse_label = f"Collapse onset t={collapse_onset}" if collapse_onset is not None else "No collapse"
        st.metric("Fatigue", f"{current_fatigue:.3f}", collapse_label)

    # Chart 1: Entropy vs Pressure
    st.markdown("## Dynamic Subsystem Analysis")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    ax1.plot(P_hist, color="gray", alpha=0.4, label="Environmental Pressure (P)")
    ax1.plot(delayed_pressure_hist, linestyle="--", label="Delayed Pressure")
    ax1.plot(H_hist, label="Entropy (H)", linewidth=2)
    ax1.axhline(H_max, color="red",       linestyle=":", linewidth=1.0, alpha=0.6, label=f"H_max = {H_max:.2f}")
    ax1.axhline(H_min, color="steelblue", linestyle=":", linewidth=1.0, alpha=0.6, label=f"H_min = {H_min:.3f}")
    annotate_saturation(ax1, saturation_events, H_max)
    annotate_regime_transitions(ax1, regime_hist)
    ax1.set_title("Internal Entropy Evolution vs Environmental Pressure")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(Phi_hist, label="Identity Rigidity (Φ_s)", linewidth=2)
    ax2.plot(fatigue_hist, label="Fatigue (F)", linestyle="--")

    # Fracture dots: crimson, suppressed post-collapse by engine
    fracture_x = [i for i, b in enumerate(breaks) if b]
    fracture_y = [Phi_hist[i] for i in fracture_x]
    if fracture_x:
        ax2.scatter(fracture_x, fracture_y, s=25, color="crimson", zorder=5, label="Fracture")

    annotate_regime_transitions(ax2, regime_hist)
    ax2.set_title("Structural Rigidity, Fatigue, and Fracture Points")
    ax2.set_xlabel("Time (t)")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    render_figure(fig, enabled=tab_sim.open)

    # Chart 2: Rupture Condition
    st.markdown("## Stress Load vs Resilience Threshold")
    fig3, ax4 = plt.subplots(figsize=(11, 4))
    ax4.plot(stress_load_hist, label="Stress Load: H × P × fatigue multiplier", linewidth=2)
    ax4.plot(threshold_hist,   label="Resilience Threshold: k × Φ_s × fatigue adjustment", linewidth=2)
    ax4.fill_between(range(T), stress_load_hist, threshold_hist,
                     where=np.array(stress_load_hist) > np.array(threshold_hist),
                     alpha=0.25, label="Fracture Zone")
    annotate_regime_transitions(ax4, regime_hist)
    if collapse_onset is not None:
        ax4.axvline(collapse_onset, color="darkred", linewidth=1.2, linestyle="--", alpha=0.7,
                    label=f"Collapse onset t={collapse_onset}")
    ax4.set_title("Rupture Condition Monitoring")
    ax4.set_xlabel("Time (t)")
    ax4.set_ylabel("Systemic Load")
    ax4.legend(loc="upper left", fontsize=8)
    ax4.grid(True, alpha=0.3)
    render_figure(fig3, enabled=tab_sim.open)

    # Chart 3: Resilience Margin
    st.markdown("## Resilience Margin and Recovery Velocity")
    fig5, ax6 = plt.subplots(figsize=(11, 4))
    ax6.plot(resilience_margin_hist, label="Resilience Margin", linewidth=2)
    ax6.plot(recovery_velocity_hist, label="Recovery Velocity", linestyle="--")

    ax6b = ax6.twinx()
    ax6b.plot(hysteresis_hist, color="purple", alpha=0.35, linewidth=1.0,
              label="Hysteresis Accumulator")
    ax6b.set_ylabel("Hysteresis Accumulator", color="purple", fontsize=8)
    ax6b.tick_params(axis="y", labelcolor="purple", labelsize=8)

    ax6.axhline(0, linewidth=1, alpha=0.6)
    annotate_regime_transitions(ax6, regime_hist)
    if collapse_onset is not None:
        ax6.axvline(collapse_onset, color="darkred", linewidth=1.2, linestyle="--", alpha=0.7,
                    label=f"Collapse onset t={collapse_onset}")
        ax6.annotate(
            "Recovery exhausted\n(post-collapse)",
            xy=(collapse_onset, 0),
            xytext=(collapse_onset + max(T // 15, 3), 0.15),
            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.0),
            fontsize=8, color="darkred",
        )
    ax6.set_title("Distance to Critical Boundary")
    ax6.set_xlabel("Time (t)")
    ax6.set_ylabel("Margin / Velocity")
    lines1, labels1 = ax6.get_legend_handles_labels()
    lines2, labels2 = ax6b.get_legend_handles_labels()
    ax6.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax6.grid(True, alpha=0.3)
    render_figure(fig5, enabled=tab_sim.open)

    # Chart 4: Phase Space
    st.markdown("## Phase Space — Entropy (H) vs Identity Rigidity (Φ_s)")
    st.markdown("""
    Traces the system trajectory through state space. Fracture events are plotted only before
    collapse onset — post-collapse, structural rupture has no remaining referent.
    """)
    fig2, ax3 = plt.subplots(figsize=(9, 5))
    points   = np.array([H_hist, Phi_hist]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, colors=plt.cm.viridis(np.linspace(0, 1, len(segments))),
                        linewidth=1.8, alpha=0.85)
    ax3.add_collection(lc)

    frac_H   = [H_hist[i]   for i, b in enumerate(breaks) if b]
    frac_Phi = [Phi_hist[i] for i, b in enumerate(breaks) if b]
    if frac_H:
        ax3.scatter(frac_H, frac_Phi, s=40, color="crimson", zorder=5, label="Fracture events")

    ax3.scatter(H_hist[0],  Phi_hist[0],  s=80, zorder=6, marker="o", color="orange", label="Start")
    ax3.scatter(H_hist[-1], Phi_hist[-1], s=80, zorder=6, marker="D", color="green",
                edgecolors="black", label="End")
    if collapse_onset is not None:
        ax3.scatter(H_hist[collapse_onset], Phi_hist[collapse_onset],
                    s=120, zorder=7, marker="X", color="red",
                    label=f"Collapse onset (t={collapse_onset})")
    ax3.axvline(H_max, color="red",       linestyle=":", linewidth=1.0, alpha=0.5, label=f"H_max = {H_max:.2f}")
    ax3.axvline(H_min, color="steelblue", linestyle=":", linewidth=1.0, alpha=0.5, label=f"H_min = {H_min:.3f}")

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, T))
    sm.set_array([])
    fig2.colorbar(sm, ax=ax3, label="Time (t)")
    ax3.set_xlim(0, max(max(H_hist) * 1.1, 0.1))
    ax3.set_ylim(0, 1.05)
    ax3.set_xlabel("Entropy H")
    ax3.set_ylabel("Identity Rigidity Φ_s")
    ax3.set_title("Phase Space Trajectory")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.3)
    render_figure(fig2, enabled=tab_sim.open)

    # Chart 5: Flow Diagnostics
    st.markdown("## Flow Diagnostics")
    fig4, ax5 = plt.subplots(figsize=(11, 4))
    ax5.plot(entropy_generation_hist, label="Entropy Generation", linewidth=2)
    ax5.plot(coherence_recovery_hist, label="Coherence Recovery", linewidth=2)
    ax5.plot(alpha_eff_hist,          label="Effective Coherence α_eff", linestyle="--")
    ax5.plot(adaptive_capacity_hist,  label="Adaptive Capacity", linestyle=":")
    annotate_regime_transitions(ax5, regime_hist)
    if collapse_onset is not None:
        ax5.axvline(collapse_onset, color="darkred", linewidth=1.2, linestyle="--", alpha=0.7,
                    label=f"Collapse onset t={collapse_onset}")
        ax5.annotate(
            "Adaptive capacity\nfloors at minimum",
            xy=(collapse_onset, 0),
            xytext=(collapse_onset + max(T // 15, 3), max(adaptive_capacity_hist) * 0.4),
            arrowprops=dict(arrowstyle="->", color="darkred", lw=1.0),
            fontsize=8, color="darkred",
        )
    ax5.set_title("Entropy Generation, Coherence Recovery, and Adaptive Capacity")
    ax5.set_xlabel("Time (t)")
    ax5.set_ylabel("Flow Magnitude")
    ax5.legend(loc="upper left", fontsize=8)
    ax5.grid(True, alpha=0.3)
    render_figure(fig4, enabled=tab_sim.open)

    # Chart 6: Regime Timeline
    st.markdown("## Regime Timeline")
    regime_to_num = {"STABLE": 5, "RECOVERY": 4, "ADAPTIVE": 3,
                     "CRITICAL": 2, "FRACTURING": 1, "COLLAPSED": 0}
    regime_numeric = [regime_to_num.get(r, 3) for r in regime_hist]
    fig6, ax7 = plt.subplots(figsize=(11, 3))
    ax7.step(range(T), regime_numeric, where="post", linewidth=2)
    annotate_regime_transitions(ax7, regime_hist, alpha=0.25)
    ax7.set_yticks(list(regime_to_num.values()))
    ax7.set_yticklabels(list(regime_to_num.keys()))
    ax7.set_title("System Regime Classification Over Time")
    ax7.set_xlabel("Time (t)")
    ax7.set_ylabel("Regime")
    ax7.grid(True, alpha=0.3)
    ax7.legend(handles=[mpatches.Patch(color="red", alpha=0.25, label="Collapsed period")],
               loc="upper right", fontsize=8)
    render_figure(fig6, enabled=tab_sim.open)


# ── Tab 3: Monte Carlo ────────────────────────────────────────────────────────

with tab_mc:
    st.markdown("## Monte Carlo Ensemble Analysis")
    st.markdown("""
    Run the simulation N times, varying only the random seed. All sidebar parameters are shared
    across every run. This separates genuine parameter effects from stochastic noise — so you can
    make statistically defensible claims about how the system behaves under a given configuration.
    """)

    n_runs = st.slider(
        "Number of runs (N)", min_value=10, max_value=500, step=10,
        key="mc_run_count",
    )

    if tab_mc.open:
        with st.spinner(f"Running {n_runs} simulations…"):
            mc = run_monte_carlo(
                alpha_base, gamma, k, H_min, H_max,
                scenario_mode, T, n_runs,
                enable_fatigue, enable_memory, enable_hysteresis, int(seed),
            )
    else:
        mc = {
            "H_traces": np.zeros((n_runs, T)),
            "regime_traces": [["STABLE"] * T for _ in range(n_runs)],
            "collapse_onsets": [None] * n_runs,
        }

    H_traces        = mc["H_traces"]
    regime_traces   = mc["regime_traces"]
    collapse_onsets = mc["collapse_onsets"]

    n_collapsed  = sum(o is not None for o in collapse_onsets)
    collapse_prob = n_collapsed / n_runs
    valid_onsets  = [o for o in collapse_onsets if o is not None]
    median_onset  = int(np.median(valid_onsets)) if valid_onsets else None
    onset_std     = int(np.std(valid_onsets))    if len(valid_onsets) > 1 else 0

    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("Collapse Probability", f"{collapse_prob:.1%}", f"{n_collapsed} / {n_runs} runs")
    with mc2:
        st.metric("Median Collapse Onset",
                  f"t = {median_onset}" if median_onset is not None else "No collapse",
                  f"± {onset_std} ticks" if onset_std else "")
    with mc3:
        st.metric("Earliest Collapse", f"t = {min(valid_onsets)}" if valid_onsets else "—")
    with mc4:
        st.metric("Latest Collapse",   f"t = {max(valid_onsets)}" if valid_onsets else "—")

    t_range = np.arange(T)

    # MC Chart 1: Survival Curve
    st.markdown("### Survival Curve — P(not collapsed at tick t)")
    st.caption("Fraction of runs still in a non-collapsed regime at each point in time.")
    survival = [
        sum(1 for o in collapse_onsets if o is None or o > t) / n_runs
        for t in range(T)
    ]
    if tab_mc.open:
        fig_mc1, ax_mc1 = plt.subplots(figsize=(11, 3.5))
        ax_mc1.plot(t_range, survival, linewidth=2.0, color="steelblue", label="Survival probability")
        ax_mc1.fill_between(t_range, survival, alpha=0.12, color="steelblue")
        ax_mc1.axhline(0.5, linestyle="--", color="gray", alpha=0.5, label="50 % threshold")
        if median_onset is not None:
            ax_mc1.axvline(median_onset, color="crimson", linestyle="--", linewidth=1.2,
                           label=f"Median onset t = {median_onset}")
        ax_mc1.set_ylim(0, 1.05)
        ax_mc1.set_xlabel("Time (t)")
        ax_mc1.set_ylabel("Fraction surviving")
        ax_mc1.set_title("Survival Curve")
        ax_mc1.legend(fontsize=8)
        ax_mc1.grid(True, alpha=0.3)
        render_figure(fig_mc1)

    # MC Chart 2: Entropy Envelope
    st.markdown("### Entropy Envelope across all runs")
    st.caption("Shaded bands show the 5th–95th percentile and IQR of entropy across all runs.")
    if tab_mc.open:
        H_p5  = np.percentile(H_traces, 5,  axis=0)
        H_p25 = np.percentile(H_traces, 25, axis=0)
        H_p50 = np.percentile(H_traces, 50, axis=0)
        H_p75 = np.percentile(H_traces, 75, axis=0)
        H_p95 = np.percentile(H_traces, 95, axis=0)

        fig_mc2, ax_mc2 = plt.subplots(figsize=(11, 3.5))
        ax_mc2.fill_between(t_range, H_p5,  H_p95, alpha=0.15, label="5th – 95th pct")
        ax_mc2.fill_between(t_range, H_p25, H_p75, alpha=0.30, label="IQR (25th – 75th)")
        ax_mc2.plot(t_range, H_p50, linewidth=2.0, label="Median H")
        ax_mc2.axhline(H_max, color="red", linestyle=":", linewidth=1.0, alpha=0.6,
                       label=f"H_max = {H_max:.2f}")
        ax_mc2.axhline(H_min, color="steelblue", linestyle=":", linewidth=1.0, alpha=0.6,
                       label=f"H_min = {H_min:.3f}")
        if median_onset is not None:
            ax_mc2.axvline(median_onset, color="crimson", linestyle="--", linewidth=1.2,
                           alpha=0.7, label=f"Median onset t = {median_onset}")
        ax_mc2.set_xlabel("Time (t)")
        ax_mc2.set_ylabel("Entropy H")
        ax_mc2.set_title("Entropy Distribution Across Runs")
        ax_mc2.legend(fontsize=8)
        ax_mc2.grid(True, alpha=0.3)
        render_figure(fig_mc2)

    # MC Chart 3: Regime Distribution
    st.markdown("### Regime Distribution Over Time")
    st.caption("Fraction of runs occupying each regime at each tick.")
    REGIME_ORDER  = ["COLLAPSED", "FRACTURING", "CRITICAL", "ADAPTIVE", "RECOVERY", "STABLE"]
    REGIME_COLORS = {
        "COLLAPSED":  "#8B0000", "FRACTURING": "#D32F2F", "CRITICAL":  "#FF8C00",
        "ADAPTIVE":   "#1976D2", "RECOVERY":   "#388E3C", "STABLE":    "#43A047",
    }
    if tab_mc.open:
        regime_fracs = {r: [] for r in REGIME_ORDER}
        for t in range(T):
            tick_regimes = [regime_traces[i][t] for i in range(n_runs)]
            for r in REGIME_ORDER:
                regime_fracs[r].append(tick_regimes.count(r) / n_runs)

        fig_mc3, ax_mc3 = plt.subplots(figsize=(11, 3.5))
        bottom = np.zeros(T)
        for r in reversed(REGIME_ORDER):
            vals_r = np.array(regime_fracs[r])
            ax_mc3.fill_between(t_range, bottom, bottom + vals_r,
                                label=r, color=REGIME_COLORS[r], alpha=0.85)
            bottom += vals_r
        ax_mc3.set_ylim(0, 1.0)
        ax_mc3.set_xlabel("Time (t)")
        ax_mc3.set_ylabel("Fraction of runs")
        ax_mc3.set_title("Regime Distribution Across Runs")
        ax_mc3.legend(loc="upper left", fontsize=8, ncol=3)
        ax_mc3.grid(True, alpha=0.2)
        render_figure(fig_mc3)

    # MC Chart 4: Collapse Onset Histogram
    if tab_mc.open and valid_onsets:
        st.markdown("### Collapse Onset Distribution")
        st.caption("When do runs collapse? Spread of first-collapse ticks.")
        fig_mc4, ax_mc4 = plt.subplots(figsize=(9, 3))
        ax_mc4.hist(valid_onsets, bins=min(30, max(T // 5, 5)),
                    color="crimson", alpha=0.75, edgecolor="white")
        ax_mc4.axvline(median_onset, color="darkred", linewidth=1.5, linestyle="--",
                       label=f"Median t = {median_onset}")
        ax_mc4.set_xlabel("Collapse onset (tick t)")
        ax_mc4.set_ylabel("Number of runs")
        ax_mc4.set_title("Distribution of Collapse Onset Times")
        ax_mc4.legend(fontsize=8)
        ax_mc4.grid(True, alpha=0.3)
        render_figure(fig_mc4)
    elif tab_mc.open:
        st.success(f"✅ No collapses detected across all {n_runs} runs under the current configuration.")


# ── Tab 4: Sensitivity Sweep ──────────────────────────────────────────────────

with tab_sens:
    st.markdown("## Parameter Sensitivity Sweep")
    st.markdown("""
    Automatically vary one parameter across its full range while keeping everything else fixed.
    For each grid point the simulator runs N independent trials and records collapse probability,
    median onset, and the full survival curve — giving you a rigorous sensitivity curve without
    touching the sliders manually.
    """)

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        sweep_label = st.selectbox(
            "Parameter to sweep", list(SWEEP_PARAMS.keys()), key="sweep_parameter"
        )
    with s_col2:
        n_grid = st.slider("Grid points", min_value=5, max_value=20, key="sweep_grid_points")
    with s_col3:
        n_runs_sweep = st.slider("Runs per grid point", min_value=10, max_value=200,
                                 step=10, key="sweep_runs_per_point")

    sp = SWEEP_PARAMS[sweep_label]
    param_values = tuple(np.linspace(sp["min"], sp["max"], n_grid).tolist())

    sweep = None
    if tab_sens.open:
        sweep_key = (
            sp["key"], param_values, alpha_base, gamma, k, H_min, H_max,
            scenario_mode, T, n_runs_sweep, enable_fatigue, enable_memory,
            enable_hysteresis, int(seed),
        )
        active_future = st.session_state.get("sweep_future")
        active_job_key = st.session_state.get("sweep_job_key")

        if st.session_state.get("sweep_results_key") == sweep_key:
            sweep = st.session_state.sweep_results
        elif active_future is not None:
            if active_job_key == sweep_key:
                st.info(
                    f"Sweeping {sweep_label} across {n_grid} points × "
                    f"{n_runs_sweep} runs in the background."
                )
                poll_sweep_progress()
            else:
                st.info("The previous sensitivity sweep is finishing before this configuration starts.")
                poll_sweep_progress()
        elif st.session_state.get("sweep_error_key") == sweep_key:
            st.error(f"Sensitivity sweep failed: {st.session_state.sweep_error}")
            if st.button("Retry sensitivity sweep"):
                st.session_state.sweep_error = None
                st.session_state.sweep_error_key = None
                st.rerun()
        else:
            if st.button("Run sensitivity sweep", type="primary", key="run_sensitivity_sweep"):
                progress = {"completed": 0, "total": len(param_values), "current": None}

                def report_progress(completed, total, current):
                    progress["completed"] = completed
                    progress["total"] = total
                    progress["current"] = current

                st.session_state.sweep_progress = progress
                st.session_state.sweep_job_key = sweep_key
                st.session_state.sweep_future = SWEEP_EXECUTOR.submit(
                    run_sensitivity_sweep,
                    sp["key"], param_values,
                    alpha_base, gamma, k, H_min, H_max,
                    scenario_mode, T, n_runs_sweep,
                    enable_fatigue, enable_memory, enable_hysteresis, int(seed),
                    report_progress,
                )
                st.info(
                    f"Sweeping {sweep_label} across {n_grid} points × "
                    f"{n_runs_sweep} runs in the background."
                )
                poll_sweep_progress()
            else:
                st.info("Choose the sweep settings, then run the analysis when ready.")

    if sweep is not None:
        vals          = [r["val"]           for r in sweep]
        col_probs     = [r["collapse_prob"]  for r in sweep]
        med_onsets    = [r["median_onset"]   for r in sweep]
        # Sensitivity Chart 1: Collapse Probability
        st.markdown("### Collapse Probability vs Parameter Value")
        st.caption("Each point is the fraction of runs that collapsed at that parameter value.")
        fig_s1, ax_s1 = plt.subplots(figsize=(10, 4))
        ax_s1.plot(vals, col_probs, marker="o", linewidth=2, markersize=6, color="crimson")
        ax_s1.fill_between(vals, col_probs, alpha=0.12, color="crimson")
        current_val = {"α": alpha_base, "γ": gamma, "k": k,
                       "H_max": H_max, "H_min": H_min}[sp["key"]]
        ax_s1.axvline(current_val, linestyle="--", color="steelblue", linewidth=1.2,
                      label=f"Current value: {current_val:.3f}")
        ax_s1.set_ylim(0, 1.05)
        ax_s1.set_xlabel(sweep_label)
        ax_s1.set_ylabel("Collapse Probability")
        ax_s1.set_title(f"Collapse Probability vs {sweep_label}")
        ax_s1.legend(fontsize=8)
        ax_s1.grid(True, alpha=0.3)
        render_figure(fig_s1)

        # Sensitivity Chart 2: Median Onset
        valid_onset_pairs = [(v, o) for v, o in zip(vals, med_onsets) if o is not None]
        if valid_onset_pairs:
            st.markdown("### Median Collapse Onset vs Parameter Value")
            st.caption("Later is more resilient. Missing points indicate no collapses at that value.")
            ov, oo = zip(*valid_onset_pairs)
            fig_s2, ax_s2 = plt.subplots(figsize=(10, 3.5))
            ax_s2.plot(ov, oo, marker="s", linewidth=2, markersize=6, color="darkorange")
            ax_s2.axvline(current_val, linestyle="--", color="steelblue", linewidth=1.2,
                          label=f"Current value: {current_val:.3f}")
            ax_s2.set_xlabel(sweep_label)
            ax_s2.set_ylabel("Median collapse tick (t)")
            ax_s2.set_title(f"Median Collapse Onset vs {sweep_label}")
            ax_s2.legend(fontsize=8)
            ax_s2.grid(True, alpha=0.3)
            render_figure(fig_s2)

        # Sensitivity Chart 3: Survival Curve Family
        st.markdown("### Survival Curve Family")
        st.caption("One curve per grid point, colored from low (dark) to high (bright) parameter value.")
        cmap = plt.cm.RdYlGn
        t_range = np.arange(T)
        fig_s3, ax_s3 = plt.subplots(figsize=(10, 4))
        for i, result in enumerate(sweep):
            color = cmap(i / max(len(sweep) - 1, 1))
            ax_s3.plot(t_range, result["survival"], color=color, linewidth=1.4, alpha=0.85)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=sp["min"], vmax=sp["max"]))
        sm.set_array([])
        fig_s3.colorbar(sm, ax=ax_s3, label=sweep_label)
        ax_s3.set_ylim(0, 1.05)
        ax_s3.set_xlabel("Time (t)")
        ax_s3.set_ylabel("Fraction surviving")
        ax_s3.set_title(f"Survival Curves — {sweep_label} sweep")
        ax_s3.grid(True, alpha=0.3)
        render_figure(fig_s3)

        # Tipping point callout
        tipping = next(
            (vals[i] for i in range(len(vals) - 1)
             if col_probs[i] < 0.5 <= col_probs[i + 1] or col_probs[i] >= 0.5 > col_probs[i + 1]),
            None,
        )
        if tipping is not None:
            st.info(f"**Tipping point detected near {sweep_label} ≈ {tipping:.3f}** — "
                    f"collapse probability crosses 50 % around this value under the current scenario.")


# ── Tab 5: Model Reference ────────────────────────────────────────────────────

with tab_model:
    st.markdown("""
    ## Model Reference

    ### Core state variables

    | Symbol | Name | Meaning |
    |---|---|---|
    | H | Organizational Entropy | Internal disorder, fragmentation, or loss of coherence |
    | Φₛ | Identity Rigidity | Structural identity and coherence of the organization |
    | P | Environmental Pressure | External stress applied to the system |
    | F | Fatigue | Accumulated structural wear |
    | α | Base Coherence | Capacity to absorb entropy |
    | γ | Adaptive Openness | Capacity to adapt under pressure |
    | k | Structural Resilience | Threshold multiplier before rupture |
    | H_max | Entropy Ceiling | Maximum entropy before system saturates |
    | H_min | Entropy Floor | Irreducible minimum disorder; organisations never reach perfect coherence |

    ### Key diagnostics

    | Diagnostic | Interpretation |
    |---|---|
    | Entropy Generation | Rate at which disorder enters the system |
    | Coherence Recovery | Capacity to reduce or absorb entropy |
    | Stress Load | Effective systemic load |
    | Resilience Threshold | Maximum load tolerated before rupture |
    | Resilience Margin | Distance between threshold and stress load |
    | Recovery Velocity | Direction and speed of entropy reduction |
    | Hysteresis Accumulator | Accumulated drag from prior negative-margin periods |

    ### Rupture condition

    A rupture event occurs when:

    `Stress Load > Resilience Threshold`

    Conceptually:

    `H × P × fatigue effect > k × Φₛ × fatigue adjustment`

    Rupture events are suppressed once the system enters COLLAPSED — at that point structural
    integrity is no longer present to fracture.

    ### Hysteresis (v0.6)

    Hysteresis drag accumulates proportionally to the depth and duration of negative resilience
    margin. It decays when the system returns to positive margin. Sensitivity raised in v0.6
    so shallow pre-collapse dips produce a visible accumulator signal.

    ### Collapse (v0.6)

    Collapse is a sticky state. Once COLLAPSED is entered (rupture + margin < −0.20), the regime
    does not self-recover within the simulation. This reflects the theoretical claim that coherence
    collapse is not automatically reversible.

    ### Entropy boundaries (v0.6)

    H is bounded between H_min and H_max. H_min (default 0.01) reflects irreducible
    organisational disorder even under ideal conditions — symmetric with the basal_entropy
    constant. H_max (default 1.50) is the saturation ceiling. Both are adjustable in the sidebar
    and are included in the sensitivity sweep.

    ### Current maturity

    **Version:** v0.6
    **Status:** Research prototype
    **Purpose:** Hypothesis exploration
    **Next stage:** Calibration and validation
    """)


# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption("""
AEDRON–ATHERA Research Platform v0.6 · Scientific Foundation Layer ·
Conceptual framework → mathematical formalization → computational simulation → empirical calibration → validation.
""")
