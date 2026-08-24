import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
BLUE = "#0079C1"; DARK = "#1B3A54"; GREY = "#7A8B97"
RED = "#D64545"; GREEN = "#2E9E5B"; AMBER = "#E8A33D"

R = json.load(open("sim_results.json"))
h = np.array(R["hours"], dtype=float)
h_soc = np.arange(0, 25)  # SoC logged at 0..24 (25 points, start + after each hour)

pv = np.array(R["pv"]); load = np.array(R["load"]); price = np.array(R["price"])
base = R["baseline"]; soh = R["soh_aware"]

fig, axes = plt.subplots(3, 1, figsize=(11.2, 7.6), sharex=True,
                         gridspec_kw={"height_ratios": [1.5, 1.15, 1.15], "hspace": 0.24})

# --- panel 1: resources & price
ax = axes[0]
ax.fill_between(h, 0, pv, color=AMBER, alpha=0.35, label="PV generation")
ax.plot(h, pv, color=AMBER, lw=1.8)
ax.plot(h, load, color=DARK, lw=1.8, label="Household load")
ax.set_ylabel("Power (kW)", fontsize=9)
ax.set_ylim(0, max(pv.max(), load.max()) * 1.25)
ax2 = ax.twinx()
ax2.step(h, price, where="post", color=RED, lw=1.5, ls="--", label="TOU tariff")
ax2.set_ylabel("Tariff (THB/kWh)", fontsize=9, color=RED)
ax2.set_ylim(0, 9)
ax2.tick_params(axis="y", colors=RED, labelsize=8)
ax.axvspan(9, 22, color=RED, alpha=0.05)
ax.text(15.5, ax.get_ylim()[1]*0.93, "on-peak tariff window", fontsize=8, color=RED, ha="center", weight="bold")
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, lb1 + lb2, fontsize=8, ncol=3, loc="upper left", frameon=False)
ax.set_title("Simulated 24 h dispatch \u2014 rule-based baseline vs SoH-aware Q-learning agent\n"
              "(held-out test day, identical PV / load / tariff, bench-scale 300 W ports)",
              fontsize=10.3, weight="bold", color=DARK, pad=8)
ax.tick_params(labelsize=8)
ax.grid(alpha=0.18)

def soc_series(log, key):
    return np.array(log[key])

# --- panel 2: baseline
ax = axes[1]
sb = soc_series(base, "soc_b"); se = soc_series(base, "soc_e")
ax.plot(h_soc, sb, color=RED, lw=2.4, label="2nd-life BESS  (SoH 74 %)")
ax.plot(h_soc, se, color=GREY, lw=2.0, ls="--", label="EV pack  (SoH 96 %)")
ax.axhspan(0, R["params"]["floor"]["bess"], color=RED, alpha=0.09)
ax.axhline(R["params"]["floor"]["bess"], color=RED, lw=1.0, ls=":", alpha=0.8)
s = R["summary"]
ax.set_ylabel("SoC (%)", fontsize=9); ax.set_ylim(0, 112)
ax.legend(fontsize=8, ncol=2, loc="lower right", frameon=False)
ax.set_title(f"BASELINE (rule-based, SoH-blind)  \u2014  bill {s['baseline']['cost']:.1f} THB   "
             f"BESS throughput {s['baseline']['thr_b']:.2f} kWh   EV throughput {s['baseline']['thr_e']:.2f} kWh",
             fontsize=9.0, color=RED, weight="bold", loc="left", pad=4)
ax.tick_params(labelsize=8); ax.grid(alpha=0.18)
ax.axvspan(9, 22, color=RED, alpha=0.05)

# --- panel 3: SoH-aware agent
ax = axes[2]
sb2 = soc_series(soh, "soc_b"); se2 = soc_series(soh, "soc_e")
ax.plot(h_soc, sb2, color=BLUE, lw=2.6, label="2nd-life BESS  (SoH 74 %)")
ax.plot(h_soc, se2, color=GREEN, lw=2.0, ls="--", label="EV pack  (SoH 96 %)")
floor_b = R["params"]["floor"]["bess"]
ax.axhspan(0, floor_b, color=BLUE, alpha=0.09)
ax.axhline(floor_b, color=BLUE, lw=1.1, ls=":", alpha=0.9)
ax.text(0.4, floor_b + 6, "SoH-derived SoC floor", fontsize=7.6, color=BLUE, ha="left", weight="bold")
ax.set_ylabel("SoC (%)", fontsize=9); ax.set_ylim(0, 112)
ax.set_xlabel("Hour of day", fontsize=9)
ax.legend(fontsize=8, ncol=2, loc="lower right", frameon=False)
ax.set_title(f"SoH-AWARE AGENT (tabular Q-learning, trained)  \u2014  bill {s['soh_aware']['cost']:.1f} THB "
             f"(\u221224.6% vs baseline)   BESS throughput {s['soh_aware']['thr_b']:.2f} kWh (\u221259% vs baseline)",
             fontsize=9.0, color=BLUE, weight="bold", loc="left", pad=4)
ax.set_xticks(range(0, 25, 2)); ax.set_xlim(0, 24)
ax.tick_params(labelsize=8); ax.grid(alpha=0.18)
ax.axvspan(9, 22, color=RED, alpha=0.05)

fig.text(0.5, 0.020,
         "Simulated result. Discretised tabular Q-learning proof-of-concept on the environment described in Section C; "
         "production agent is the continuous SAC formulation of Section D. To be cross-checked against bench measurements in test stage T5.",
         ha="center", fontsize=8.0, color=GREY, style="italic")

plt.savefig("fig4_dispatch.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("fig4_dispatch.png regenerated from sim_results.json")

# also print a compact ablation table for the doc
c = R["summary"]["cost_only"]; b = R["summary"]["baseline"]; a = R["summary"]["soh_aware"]
print("\nAblation table (held-out test day):")
print(f"{'Controller':22s} {'Bill (THB)':>11s} {'BESS kWh':>10s} {'EV kWh':>8s} {'EV share':>9s}")
for name, d in [("Baseline (rule-based)", b), ("Cost-only RL (no deg.)", c), ("SoH-aware RL (ours)", a)]:
    share = d["thr_e"] / (d["thr_b"] + d["thr_e"])
    print(f"{name:22s} {d['cost']:11.2f} {d['thr_b']:10.2f} {d['thr_e']:8.2f} {share:9.2f}")
