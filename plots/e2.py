"""E2 table and plot from the raw measurements in results/e2/ (experiments/e2_threshold.sh).

Usage:
    docker compose exec spark-master python3 plots/e2.py

Author: Jiří Kantor (xkanto16)
"""
import pandas as pd

from style import INK2, SERIES, plt

D = "results/e2"
runs = pd.read_csv(f"{D}/runs.csv")
runs["method"] = runs.algo.str.upper() + runs.max_iter.fillna(0).astype(int).map(lambda i: f" ({i} rounds)" if i else "")

# table required by the assignment: per threshold and algorithm (mean over repetitions)
table = (runs.groupby(["threshold", "method"])
         .agg(runs=("rep", "count"), edges=("edges", "first"), clusters=("clusters", "mean"),
              largest=("largest", "mean"), singletons=("singletons", "mean"), in_nontrivial=("in_nontrivial", "mean"),
              purity=("purity", "mean"), purity_std=("purity", "std"), completeness=("completeness", "mean"),
              completeness_std=("completeness", "std"), seconds_mean=("seconds", "mean"), seconds_std=("seconds", "std")))
table.round(4).to_csv(f"{D}/summary.csv")
pd.set_option("display.width", 250)
print(table.round(3).to_string())

# purity and completeness vs threshold: color = algorithm, line style = metric
main = table.reset_index()
main = main[main.method.isin(["CC", "LPA (5 rounds)"])]
fig, ax = plt.subplots(figsize=(6, 3.6))
for (method, d), color in zip(main.groupby("method"), SERIES):
    ax.plot(d.threshold, d.purity * 100, color=color, lw=2, marker="o", ms=5, label=f"{method}: purity")
    ax.plot(d.threshold, d.completeness * 100, color=color, lw=2, marker="s", ms=5, ls="--",
            label=f"{method}: completeness")
ax.set(xlabel="similarity threshold (Jaccard)", ylabel="% of samples",
       title="Cluster quality vs threshold (all 377k samples, avclass families)")
ax.set_xticks(sorted(main.threshold.unique()))
ax.legend(loc="center right", fontsize=8)
ax.text(0.99, 0.02, "samples without edges = singleton clusters", transform=ax.transAxes, ha="right",
        va="bottom", color=INK2, fontsize=8)
fig.savefig(f"{D}/e2_quality.png")
print("plots written to", D)
