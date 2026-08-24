"""
EcoConnect EMS -- proof-of-concept simulation environment.

A discretised, hourly Home Energy Management MDP used to validate the
reward formulation (Figure 3) before scaling to the continuous SAC agent
described in the proposal. Two real battery modules with different SoH,
a PV profile, a household load profile and a MEA-like TOU tariff.

Three controllers are compared on an identical held-out test day:
  1. Baseline       - rule-based TOU threshold controller (SoH-blind)
  2. Cost-only RL    - tabular Q-learning, reward = -grid cost only
  3. SoH-aware RL    - tabular Q-learning, reward = -grid cost - degradation term

This produces genuine simulated numbers (not scripted) for the proposal's
Demonstration section and for Figure 4.
"""
import numpy as np
import json

rng = np.random.default_rng(7)

# ---------------------------------------------------------------
# Environment definition
# ---------------------------------------------------------------
HOURS = 24
RATE_KW = 0.30                # per-battery max charge/discharge rate (matches bench 300-500 W port rating)
CAP_NOM = 1.5                 # kWh, nominal module capacity (bench-scale second-life / V2H modules)
SOH = {"bess": 0.74, "ev": 0.96}
CAP = {k: CAP_NOM * v for k, v in SOH.items()}
FLOOR = {k: 15 + (1 - v) * 100 * 0.60 for k, v in SOH.items()}   # SoH-derived SoC floor (%)
CEIL = {"bess": 95.0, "ev": 95.0}
DEG_WEIGHT = {k: (1.0 / v) ** 1.6 for k, v in SOH.items()}       # per-module degradation weighting w(SoH)
EV_DEPARTURE_HOUR = 7
EV_DEPARTURE_MIN_SOC = 60.0
LAMBDA1 = 2.5
LAMBDA2 = 50.0

def pv_profile(noise=0.0):
    h = np.arange(HOURS)
    base = np.clip(1.05 * np.exp(-((h - 12.3) ** 2) / (2 * 2.5 ** 2)), 0, None)
    base *= (1 - 0.30 * np.exp(-((h - 14.2) ** 2) / 0.5))
    if noise:
        base = np.clip(base + rng.normal(0, noise, HOURS), 0, None)
    return base

def load_profile(noise=0.0):
    h = np.arange(HOURS)
    base = (0.15 + 0.35 * np.exp(-((h - 7.5) ** 2) / (2 * 1.1 ** 2))
                 + 0.65 * np.exp(-((h - 19.3) ** 2) / (2 * 2.0 ** 2))
                 + 0.04 * np.sin(h))
    base = np.clip(base, 0.10, None)
    if noise:
        base = np.clip(base + rng.normal(0, noise, HOURS), 0.08, None)
    return base

def price_profile():
    h = np.arange(HOURS)
    return np.where((h >= 9) & (h < 22), 5.8, 2.6)   # THB/kWh, MEA-like TOU

def soc_bin(soc):
    return int(np.clip(round(soc / 10.0), 0, 10))     # 11 bins, 0..100 in steps of 10

def deg_cost(module, soc_before, soc_after, throughput_kwh):
    if throughput_kwh <= 0:
        return 0.0
    soc_min = min(soc_before, soc_after)
    depth_mult = 1.0 if soc_min >= 50 else 1.0 + (50 - soc_min) / 50.0 * 1.5
    return DEG_WEIGHT[module] * throughput_kwh * depth_mult

ACTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
# each entry: (bess_action, ev_action), -1=discharge, 0=hold, +1=charge

def step(state, action_idx, pv, load, price, hour, use_degradation):
    soc_b, soc_e = state
    a_b, a_e = ACTIONS[action_idx]

    def apply(module, soc, act):
        floor, ceil = FLOOR[module], CEIL[module]
        cap = CAP[module]
        if act == 1:  # charge
            headroom_kwh = max(0.0, (ceil - soc) / 100.0 * cap)
            e = min(RATE_KW, headroom_kwh)
            soc_new = soc + e / cap * 100.0
            return soc_new, -e, e     # supplied_to_load = -e (draws power), throughput=e
        elif act == -1:  # discharge
            avail_kwh = max(0.0, (soc - floor) / 100.0 * cap)
            e = min(RATE_KW, avail_kwh)
            soc_new = soc - e / cap * 100.0
            return soc_new, e, e
        else:
            return soc, 0.0, 0.0

    soc_b2, net_b, thr_b = apply("bess", soc_b, a_b)
    soc_e2, net_e, thr_e = apply("ev", soc_e, a_e)

    net_before = load - pv                       # +ve = deficit, -ve = surplus
    battery_net = net_b + net_e                  # +ve = batteries supplying power
    grid_import = max(0.0, net_before - battery_net)
    grid_cost = price * grid_import

    if use_degradation:
        dcost = deg_cost("bess", soc_b, soc_b2, thr_b) + deg_cost("ev", soc_e, soc_e2, thr_e)
    else:
        dcost = 0.0

    unmet_penalty = 0.0
    if hour == EV_DEPARTURE_HOUR and soc_e2 < EV_DEPARTURE_MIN_SOC:
        unmet_penalty = (EV_DEPARTURE_MIN_SOC - soc_e2)

    reward = -grid_cost - LAMBDA1 * dcost - LAMBDA2 * unmet_penalty
    return (soc_b2, soc_e2), reward, grid_cost, dcost, thr_b, thr_e, grid_import

# ---------------------------------------------------------------
# Tabular Q-learning
# ---------------------------------------------------------------
def train_agent(use_degradation, episodes=6000, seed=1):
    local_rng = np.random.default_rng(seed)
    n_soc = 11
    Q = np.zeros((HOURS, n_soc, n_soc, len(ACTIONS)))
    alpha, gamma = 0.15, 0.95
    price = price_profile()

    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (episodes * 0.7))
        pv = pv_profile(noise=0.25)
        load = load_profile(noise=0.15)
        soc_b = local_rng.uniform(FLOOR["bess"] + 5, 70)
        soc_e = local_rng.uniform(FLOOR["ev"] + 5, 70)
        for hnr in range(HOURS):
            sb, se = soc_bin(soc_b), soc_bin(soc_e)
            if local_rng.random() < eps:
                a_idx = local_rng.integers(0, len(ACTIONS))
            else:
                a_idx = int(np.argmax(Q[hnr, sb, se]))
            (soc_b2, soc_e2), r, *_ = step((soc_b, soc_e), a_idx, pv[hnr], load[hnr],
                                            price[hnr], hnr, use_degradation)
            nb, ne = soc_bin(soc_b2), soc_bin(soc_e2)
            nxt_h = (hnr + 1) % HOURS
            best_next = np.max(Q[nxt_h, nb, ne])
            Q[hnr, sb, se, a_idx] += alpha * (r + gamma * best_next - Q[hnr, sb, se, a_idx])
            soc_b, soc_e = soc_b2, soc_e2
    return Q

def rule_based_action(soc_b, soc_e, price, hnr):
    on_peak = price > 4.0
    def choose(soc, floor, ceil):
        if on_peak and soc > floor:
            return -1
        if (not on_peak) and soc < ceil:
            return 1
        return 0
    return choose(soc_b, FLOOR["bess"], CEIL["bess"]), choose(soc_e, FLOOR["ev"], CEIL["ev"])

def evaluate(policy_fn, pv, load, price, soc0_b, soc0_e):
    soc_b, soc_e = soc0_b, soc0_e
    log = {"soc_b": [soc_b], "soc_e": [soc_e], "grid_cost": [], "dcost": [],
           "thr_b": [], "thr_e": [], "grid_import": []}
    for hnr in range(HOURS):
        a_idx = policy_fn(soc_b, soc_e, price[hnr], hnr)
        (soc_b2, soc_e2), r, gcost, dcost, thr_b, thr_e, gimp = step(
            (soc_b, soc_e), a_idx, pv[hnr], load[hnr], price[hnr], hnr, True)
        log["soc_b"].append(soc_b2); log["soc_e"].append(soc_e2)
        log["grid_cost"].append(gcost); log["dcost"].append(dcost)
        log["thr_b"].append(thr_b); log["thr_e"].append(thr_e)
        log["grid_import"].append(gimp)
        soc_b, soc_e = soc_b2, soc_e2
    return log

# ---------------------------------------------------------------
# Train both agents
# ---------------------------------------------------------------
print("Training cost-only agent (no degradation term) ...")
Q_cost_only = train_agent(use_degradation=False, episodes=6000, seed=1)
print("Training SoH-aware agent (with degradation term) ...")
Q_soh_aware = train_agent(use_degradation=True, episodes=6000, seed=2)

def q_policy(Q):
    def fn(soc_b, soc_e, price, hnr):
        sb, se = soc_bin(soc_b), soc_bin(soc_e)
        return int(np.argmax(Q[hnr, sb, se]))
    return fn

def rb_policy(soc_b, soc_e, price, hnr):
    a_b, a_e = rule_based_action(soc_b, soc_e, price, hnr)
    return ACTIONS.index((a_b, a_e))

# ---------------------------------------------------------------
# Evaluate all three on an identical held-out test day
# ---------------------------------------------------------------
test_pv = pv_profile(noise=0.0)
test_load = load_profile(noise=0.0)
test_price = price_profile()
SOC0_B, SOC0_E = 45.0, 45.0

log_base = evaluate(rb_policy, test_pv, test_load, test_price, SOC0_B, SOC0_E)
log_cost = evaluate(q_policy(Q_cost_only), test_pv, test_load, test_price, SOC0_B, SOC0_E)
log_soh = evaluate(q_policy(Q_soh_aware), test_pv, test_load, test_price, SOC0_B, SOC0_E)

def summarise(name, log):
    total_cost = sum(log["grid_cost"])
    total_thr_b = sum(log["thr_b"])
    total_thr_e = sum(log["thr_e"])
    min_soc_b = min(log["soc_b"])
    print(f"{name:10s}  grid cost = {total_cost:6.2f} THB   "
          f"BESS throughput = {total_thr_b:5.2f} kWh   EV throughput = {total_thr_e:5.2f} kWh   "
          f"min BESS SoC = {min_soc_b:5.1f}%")
    return dict(cost=total_cost, thr_b=total_thr_b, thr_e=total_thr_e, min_soc_b=min_soc_b)

print("\n--- Held-out test day results ---")
s_base = summarise("Baseline", log_base)
s_cost = summarise("Cost-only", log_cost)
s_soh = summarise("SoH-aware", log_soh)

bill_reduction = (1 - s_soh["cost"] / s_base["cost"]) * 100
thr_reduction = (1 - s_soh["thr_b"] / s_base["thr_b"]) * 100
bill_reduction_vs_costonly = (1 - s_soh["cost"] / s_cost["cost"]) * 100
thr_reduction_vs_costonly = (1 - s_soh["thr_b"] / s_cost["thr_b"]) * 100
ev_share_base = s_base["thr_e"] / (s_base["thr_b"] + s_base["thr_e"])
ev_share_soh = s_soh["thr_e"] / (s_soh["thr_b"] + s_soh["thr_e"])

print(f"\nSoH-aware vs Baseline:   bill -{bill_reduction:.1f}%,  BESS throughput -{thr_reduction:.1f}%")
print(f"SoH-aware vs Cost-only:  bill -{bill_reduction_vs_costonly:+.1f}%,  BESS throughput -{thr_reduction_vs_costonly:.1f}%")
print(f"EV share of battery throughput:  baseline={ev_share_base:.2f}  SoH-aware={ev_share_soh:.2f}")

results = dict(
    hours=list(range(HOURS)), pv=test_pv.tolist(), load=test_load.tolist(), price=test_price.tolist(),
    baseline=log_base, cost_only=log_cost, soh_aware=log_soh,
    summary=dict(baseline=s_base, cost_only=s_cost, soh_aware=s_soh,
                 bill_reduction_vs_baseline_pct=bill_reduction,
                 throughput_reduction_vs_baseline_pct=thr_reduction,
                 bill_change_vs_costonly_pct=bill_reduction_vs_costonly,
                 throughput_reduction_vs_costonly_pct=thr_reduction_vs_costonly,
                 ev_share_baseline=ev_share_base, ev_share_soh_aware=ev_share_soh),
    params=dict(soh=SOH, floor=FLOOR, ceil=CEIL, deg_weight=DEG_WEIGHT,
                lambda1=LAMBDA1, lambda2=LAMBDA2, rate_kw=RATE_KW, cap_nom=CAP_NOM)
)
with open("sim_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nWritten sim_results.json")
