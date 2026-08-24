# EcoConnect EMS — Degradation-Aware Home Energy Scheduling

Proof-of-concept simulation environment for **Delta Cup 2026 (Track: Energy)**.

This repository contains the reinforcement-learning environment and the trained
proof-of-concept agents referenced in our proposal, together with the raw results
used to produce Figure 4.

---

## What problem this solves

A Thai home with rooftop PV, a second-life battery and an EV owns **two storage
assets of very different health**. Retired EV packs retain roughly 70–80% of their
original capacity, and a scheduler that treats both packs identically will destroy
the weaker one first.

Published home-energy-management schedulers optimise against a single, healthy
battery. The decision axis they are missing is not *"charge or discharge"* but
**"which pack, and at what cost to its remaining life"**.

## Our contribution — term 2 of the reward

```
R_t  =  − c_t · P_grid · Δt        (term 1: energy cost — standard)
        − λ₁ · Σ_m w(SoH_m) · D_m  (term 2: per-module degradation — OURS)
        − λ₂ · U_t                 (term 3: unmet demand — standard)
```

`D_m` combines Ah-throughput, depth-of-discharge stress and a C-rate penalty for
module *m*, weighted by `w(SoH_m)` — an estimate derived from the module's internal
resistance. Because the weighting is **per module** rather than aggregate, the agent
learns that energy routed through a healthy pack is cheaper in expectation than the
same energy routed through a degraded one.

---

## Results

Three controllers, evaluated on an identical **held-out test day**:

| Controller | Bill (THB) | 2nd-life BESS throughput | EV share of cycling |
|---|---|---|---|
| Baseline (rule-based, SoH-blind) | 30.34 | 1.87 kWh | 57% |
| Cost-only RL (degradation term off) | 24.64 | 3.67 kWh | 52% |
| **SoH-aware RL (ours)** | **22.87** | **0.76 kWh** | **73%** |

Three things come out of this:

1. **Bill falls 24.6%** against the baseline — inside our 20–30% target range, and
   this is still the discretised proof-of-concept, not the continuous SAC agent.
2. **Degraded-pack throughput falls 59%** vs baseline and **79%** vs the cost-only
   agent, while EV-pack throughput falls far less. The *composition* of cycling
   shifts from 57% to 73% EV — this is substitution, not just using the batteries
   less.
3. **Protecting the weak pack cost nothing.** The SoH-aware agent's bill is slightly
   *lower* than the cost-only agent's despite discharging far less, because the
   cost-only agent's extra cycling was arbitrage that the degradation penalty
   correctly judged not worth the wear.

---

## Running it

Requires Python 3 and NumPy only.

```bash
pip install numpy
python env_sim.py
```

Runs in about 10 seconds. Trains both agents from scratch, evaluates all three
controllers, prints the table above and writes `sim_results.json`.

To regenerate the dispatch figure (needs `matplotlib`):

```bash
python regen_fig4.py
```

---

## Environment

| | |
|---|---|
| Decision step | 1 hour, 24-hour episode |
| State | `(SoC_bess, SoC_ev)` discretised into 11 bins each, × 24 hours |
| Action | 9 combinations of `{charge, hold, discharge}` per pack |
| Algorithm | Tabular Q-learning, 6,000 episodes, α = 0.15, γ = 0.95, ε-greedy decay |
| Tariff | MEA-like TOU: 5.8 THB/kWh on-peak (09:00–22:00), 2.6 off-peak |
| Storage | 2nd-life BESS at SoH 0.74, EV pack at SoH 0.96, 1.5 kWh nominal each |
| Port rating | 0.30 kW — matches the 300 W bench converter in the proposal |
| Constraints | SoH-derived SoC floors, EV departure SoC ≥ 60% at 07:00 |

Training uses PV and load profiles with injected noise; evaluation uses a clean
held-out day the agents never saw.

## Key parameters worth changing

- `LAMBDA1` (default 2.5) — weight on the degradation term. Set it to 0 to reproduce
  the cost-only ablation. Sweeping it from 1.0 to 3.0 trades bill against pack
  protection; 2.5 is where substitution behaviour appears without a meaningful
  cost penalty.
- `SOH` — the two modules' state of health. Widen the gap to make the substitution
  effect more pronounced.
- `DEG_WEIGHT` — exponent controlling how sharply degradation cost rises as SoH falls.

---

## Scope and honesty notes

- This is a **discretised proof-of-concept** built to validate the reward design
  before committing to the full implementation. The production agent described in
  the proposal is a continuous Soft Actor-Critic formulation with an LSTM forecasting
  layer; neither is in this repository yet.
- PV and load profiles are **synthetic** (analytic curves plus noise), not measured
  Bangkok data. Replacing them with NASA POWER / Solcast irradiance and a real
  metered load profile is the next step.
- Battery degradation uses a **simplified proxy**, not an electrochemical ageing
  model.
- Results are **simulated**, not measured on hardware. Bench validation against two
  real second-life modules is test stage T6 in our proposal.

## Files

| File | |
|---|---|
| `env_sim.py` | Environment, Q-learning training, evaluation of all three controllers |
| `regen_fig4.py` | Produces the dispatch figure from `sim_results.json` |
| `sim_results.json` | Raw logged output: hourly SoC, grid cost, throughput per controller |

## Team Power for new gen KMITL

Delta Cup 2026 — Track: Energy
Department of Electrical Engineering

## License

MIT
