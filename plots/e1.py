"""E1 plots and summary table from the raw measurements in results/e1/ (experiments/e1_hash_tables.sh).

Usage:
    docker compose exec spark-master python3 plots/e1.py

Author: Jiří Kantor (xkanto16)
"""
import numpy as np
import pandas as pd

from style import BLUE, INK2, SERIES, plt

D = "results/e1"
runs = pd.read_csv(f"{D}/runs.csv")
rec = pd.read_csv(f"{D}/recall.csv")
ks = sorted(runs.tables.unique())

# summary table: mean / std / min / max over repetitions (seeds)
cost = runs.groupby("tables").agg(runs=("seed", "count"), seconds_mean=("seconds", "mean"),
                                  seconds_std=("seconds", "std"), seconds_min=("seconds", "min"),
                                  seconds_max=("seconds", "max"),
                                  shuffle_mib_mean=("shuffle_write", lambda s: s.mean() / 2**20),
                                  edges_mean=("edges", "mean"))
r = rec[rec.kind == "min_sim_no_identical"].pivot_table(index="tables", columns="x", values="recall",
                                                         aggfunc=["mean", "std"])
r.columns = [f"recall_{agg}_t{x:g}" for agg, x in r.columns]
summary = cost.join(r)
summary.round(4).to_csv(f"{D}/summary.csv")
print(summary.round(3).to_string())

# 1) recall vs number of hash tables (identical pairs excluded), with the theoretical lower bound
fig, ax = plt.subplots(figsize=(6, 3.6))
grid = np.linspace(1, max(ks), 200)
for t, color in zip([0.3, 0.4, 0.5], SERIES):
    g = rec[(rec.kind == "min_sim_no_identical") & (rec.x == t)].groupby("tables").recall
    m, lo, hi = g.mean(), g.min(), g.max()
    ax.errorbar(m.index, m * 100, yerr=[(m - lo) * 100, (hi - m) * 100], color=color, lw=2, marker="o",
                ms=5, capsize=3, label=f"pairs with J >= {t}")
    ax.plot(grid, (1 - (1 - t) ** grid) * 100, color=color, lw=1, ls="--")
ax.plot([], [], color=INK2, lw=1, ls="--", label="theory 1-(1-t)^k (lower bound)")
ax.set(xscale="log", xlabel="number of hash tables k", ylabel="recall (%)",
       title="LSH recall vs exact join (5k sample, identical sets excluded)")
ax.set_xticks(ks, [str(k) for k in ks])
ax.legend(loc="lower right")
fig.savefig(f"{D}/e1_recall.png")

# 2) recall per similarity band vs theory 1-(1-J)^k: the LSH "S-curve" for small k
fig, ax = plt.subplots(figsize=(6, 3.6))
jj = np.linspace(0.3, 1, 100)
for k, color in zip([1, 2, 3], SERIES):
    g = rec[(rec.kind == "band") & (rec.tables == k) & (rec.x < 1)].groupby("x").recall.mean()
    ax.plot(g.index + 0.05, g * 100, color=color, lw=2, marker="o", ms=5, label=f"k = {k} (measured)")
    ax.plot(jj, (1 - (1 - jj) ** k) * 100, color=color, lw=1, ls="--")
ax.plot([], [], color=INK2, lw=1, ls="--", label="theory 1-(1-J)^k")
ax.set(xlabel="exact Jaccard similarity of the pair (band midpoint)", ylabel="pairs found (%)",
       title="Probability that LSH finds a pair, by similarity")
ax.legend(loc="lower right")
fig.savefig(f"{D}/e1_recall_bands.png")

# 3) cost: runtime and shuffle (two panels, no dual axis)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
a1.errorbar(cost.index, cost.seconds_mean, yerr=cost.seconds_std.fillna(0), color=BLUE, lw=2, marker="o",
            ms=5, capsize=3)
a1.set(ylabel="LSH join runtime (s, mean ± std)", title="Runtime", ylim=(0, None))
a2.plot(cost.index, cost.shuffle_mib_mean, color=BLUE, lw=2, marker="o", ms=5)
a2.set(ylabel="shuffle write (MiB)", title="Shuffle size", ylim=(0, None))
for a in (a1, a2):
    a.set(xscale="log", xlabel="number of hash tables k")
    a.set_xticks(ks, [str(k) for k in ks])
fig.tight_layout()
fig.savefig(f"{D}/e1_cost.png")
print("plots written to", D)
