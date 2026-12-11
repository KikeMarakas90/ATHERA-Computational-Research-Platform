# AEDRON–ATHERA Computational Research Platform

AEDRON–ATHERA is a computational research platform for exploring how organizations evolve under environmental pressure. It models organizations as dynamic systems in which internal entropy, structural identity, fatigue, adaptive capacity, and resilience interact over time.

The simulations are intended for research exploration. Empirical calibration and validation are needed before using model outputs to make claims about real organizations.

## Platform features

- Adjust system parameters and select an environmental pressure scenario.
- Track stable, adaptive, critical, fracturing, and collapsed regimes.
- Compare stress load with the system’s resilience threshold.
- Inspect the system trajectory in the phase-space chart.
- Run Monte Carlo ensembles to distinguish stochastic variation from parameter effects.
- Sweep model parameters to identify sensitivity and potential tipping points.

## How to use the platform

1. Adjust the system parameters in the sidebar.
2. Select an environmental pressure scenario.
3. Observe how the system moves between stable, adaptive, critical, fracturing, and collapsed regimes.
4. Compare the stress load against the resilience threshold.
5. Use the phase-space chart to understand the system’s trajectory.
6. Run Monte Carlo to separate stochastic noise from genuine parameter effects.
7. Use the Sensitivity tab to find tipping points.

## What to look for

- When entropy rises faster than coherence recovery, the system approaches instability.
- When stress load exceeds the resilience threshold, the system enters fracture.
- When fatigue accumulates, recovery slows. Hysteresis drag grows with the depth and duration of negative resilience margin.
- When resilience margin stays negative, the system remains outside its viability corridor.
- Red shading on charts marks periods in the **COLLAPSED** regime.
- A dotted red vertical line marks the first tick where entropy reaches `H_max`.

## Suggested experiments

1. **Structural resilience:** Increase `k` and observe whether rupture is delayed.
2. **Coherence capacity:** Increase `α` and observe entropy absorption.
3. **Adaptive openness:** Increase `γ` under volatile pressure.
4. **Fatigue effect:** Disable fatigue and compare time to fracture.
5. **Scenario comparison:** Compare Stable Pressure, Shock Event, and Regulatory Disruption.
6. **Entropy ceiling:** Increase `H_max`. Does higher saturation tolerance delay or merely postpone collapse?
7. **Hysteresis depth:** Disable hysteresis and observe how quickly the system recovers after a fracture episode.
8. **Monte Carlo:** Fix parameters, increase the number of runs, and check whether collapse probability is driven by structure or noise.
9. **Sensitivity sweep:** Sweep `k` across its range under Crisis Wave and find where collapse probability crosses 50%.

## Run locally

Install the dashboard dependencies and start Streamlit:

```bash
python -m pip install -r artifacts/dashboard/requirements.txt
streamlit run artifacts/dashboard/main.py
```

## Repository layout

- `artifacts/dashboard/` — Streamlit research platform and ATHERA simulation engine.
- `artifacts/api-server/` — API service.
- `artifacts/mockup-sandbox/` — component preview sandbox.
- `lib/` — shared API and database packages.
