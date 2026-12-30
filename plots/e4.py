"""E4 plots and summary tables from the raw measurements in results/e4/ (experiments/e4_skew.sh)
and results/e4_quality/ (experiments/e4_quality.sh).

Usage:
    docker compose exec spark-master python3 plots/e4.py

Author: Jiří Kantor (xkanto16)
"""
import numpy as np
import pandas as pd

from style import BLUE, INK2, SERIES, plt

D = "results/e4"
KEY = ["max_df", "dedup", "aqe"]
runs = pd.read_csv(f"{D}/runs.csv")
stages = pd.read_csv(f"{D}/stages.csv")
tasks = pd.read_csv(f"{D}/tasks.csv")
NAMES = {(1.0, False, True): "no treatment", (1.0, False, False): "no treatment, AQE off",
         (0.1, False, True): "filter >10% features", (1.0, True, True): "merge identical sets",
         (0.1, True, True): "merge + filter"}
order = list(NAMES)

# heaviest stage of every run = the one with the slowest task; its task durations show the skew
heavy = stages.loc[stages.groupby(["seed"] + KEY).task_max_ms.idxmax(), ["seed", "stage"] + KEY]
ht = tasks.merge(heavy, on=["seed", "stage"] + KEY)
skew = ht.groupby(["seed"] + KEY).duration_ms.agg(["count", "median", "max"]).reset_index()
skew["max_over_median"] = skew["max"] / skew["median"]

summary = (runs.merge(skew, on=["seed"] + KEY).groupby(KEY)
           .agg(runs=("seed", "count"), samples=("samples", "mean"), lsh_input=("lsh_input", "mean"),
                seconds_mean=("seconds", "mean"), seconds_std=("seconds", "std"),
                prep_seconds_mean=("prep_seconds", "mean"),
                shuffle_mib_mean=("shuffle_write", lambda s: s.mean() / 2**20), edges_mean=("edges", "mean"),
                heavy_stage_tasks=("count", "mean"), task_median_s=("median", lambda s: s.mean() / 1000),
                task_max_s=("max", lambda s: s.mean() / 1000), max_over_median=("max_over_median", "mean"))
           .reindex(order))
summary.insert(0, "variant", [NAMES[i] for i in summary.index])
summary.round(3).to_csv(f"{D}/summary.csv")
pd.set_option("display.width", 250)
print(summary.round(2).to_string())

# 1) task durations in the heaviest stage, all seeds pooled: skew = a few tasks far above the rest
fig, ax = plt.subplots(figsize=(6.4, 4.0))
rng = np.random.default_rng(0)
for i, key in enumerate(order):
    d = ht[(ht.max_df == key[0]) & (ht.dedup == key[1]) & (ht.aqe == key[2])].duration_ms / 1000
    ax.scatter(d, i + rng.uniform(-0.18, 0.18, len(d)), s=14, color=BLUE, alpha=0.5, linewidths=0)
    ax.plot([d.median()] * 2, [i - 0.3, i + 0.3], color=INK2, lw=2)
ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
ax.invert_yaxis()
ax.set(xscale="log", xlabel="task duration in the heaviest stage (s, log scale; bar = median)",
       title="LSH join tasks: skew per treatment (n = 15k, k = 5, 3 seeds)")
fig.savefig(f"{D}/e4_tasks.png")

# 2) cost per treatment: runtime and shuffle (two panels, log scale: the untreated run is ~100x larger)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
y = np.arange(len(order))
a1.errorbar(summary.seconds_mean, y, xerr=summary.seconds_std.fillna(0), fmt="o", color=BLUE, ms=6, capsize=3)
a1.set(xscale="log", xlabel="LSH join runtime (s, mean ± std, log)", title="Runtime")
a2.plot(summary.shuffle_mib_mean, y, "o", color=BLUE, ms=6)
a2.set(xscale="log", xlabel="shuffle write (MiB, log)", title="Shuffle size")
a1.set_yticks(y, summary.variant)
a1.invert_yaxis()
for a, col, fmt in [(a1, "seconds_mean", "{:.0f} s"), (a2, "shuffle_mib_mean", "{:.0f} MiB")]:
    for yi, v in zip(y, summary[col]):
        a.annotate(fmt.format(v), (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", color=INK2)
fig.tight_layout()
fig.savefig(f"{D}/e4_cost.png")

# 3) effect on cluster quality: the same clustering with vs without the frequent-feature filter (3 LSH seeds)
Q = "results/e4_quality"
q = pd.read_csv(f"{Q}/runs.csv")
q["variant"] = q.edges_list.str.contains("maxdf0.1").map({False: "merge only", True: "merge + filter"})
quality = (q.groupby(["algo", "threshold", "variant"])
           .agg(runs=("rep", "count"), edges=("edges", "mean"), clusters=("clusters", "mean"),
                largest=("largest", "mean"), singletons=("singletons", "mean"),
                purity=("purity", "mean"), purity_std=("purity", "std"),
                completeness=("completeness", "mean"), completeness_std=("completeness", "std")))
quality.round(4).to_csv(f"{Q}/summary.csv")
print(quality.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (algo, d) in zip(axes, quality.reset_index().groupby("algo")):
    for (variant, v), color in zip(d.groupby("variant", sort=False), SERIES):
        for metric, ls, marker in [("purity", "-", "o"), ("completeness", "--", "s")]:
            ax.errorbar(v.threshold, v[metric] * 100, yerr=v[f"{metric}_std"] * 100, color=color, lw=2, ls=ls,
                        marker=marker, ms=5, capsize=3, label=f"{variant}: {metric}")
    ax.set(xlabel="similarity threshold (Jaccard)", title={"cc": "Connected components", "lpa": "Label propagation"}[algo])
    ax.set_xticks(sorted(d.threshold.unique()))
axes[0].set_ylabel("% of samples (mean ± std over 3 LSH seeds)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.07))
fig.suptitle("Effect of the >10% feature filter on cluster quality (n = 15k, k = 5)")
fig.tight_layout()
fig.savefig(f"{Q}/e4_quality.png")
print("plots written to", D, "and", Q)
