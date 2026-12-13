"""Plots for the EDA tables in results/eda/ (produced by jobs/02_eda.py).

docker compose exec spark-master python3 plots/eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "results/eda"
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def note(ax, text):
    ax.text(0.98, 0.95, text, transform=ax.transAxes, ha="right", va="top", color=INK2)


# 1) Rank-frequency of features (Zipf-like long tail)
h = pd.read_csv(f"{D}/df_histogram.csv").sort_values("df", ascending=False)
df_sorted = np.repeat(h.df.to_numpy(), h.n_features.to_numpy())
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.loglog(np.arange(1, len(df_sorted) + 1), df_sorted, color=BLUE, lw=2)
ax.set(xlabel="feature rank", ylabel="samples containing the feature (df)",
       title="Import frequency: a few features everywhere, a long tail of rare ones")
singles = int(h.loc[h.df == 1, "n_features"].sum())
note(ax, f"{len(df_sorted):,} distinct features\n{singles:,} ({singles / len(df_sorted):.0%}) occur in 1 sample only")
fig.savefig(f"{D}/feature_rank_frequency.png")

# 2) Top 20 features by share of samples
t = pd.read_csv(f"{D}/top_features.csv").head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 5))
ax.barh(t.feature, t.share * 100, color=BLUE, height=0.7)
for y, v in enumerate(t.share * 100):
    ax.text(v + 0.5, y, f"{v:.0f} %", va="center", color=INK2, fontsize=8)
ax.set(xlabel="% of samples", title="20 most frequent imports")
ax.grid(axis="y", visible=False)
fig.savefig(f"{D}/top_features.png")

# 3) Imports per sample (log bins)
s = pd.read_csv(f"{D}/imports_per_sample.csv")
bins = np.unique(np.round(np.logspace(0, np.log10(s.n_imports.max() + 1), 40)))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(s.n_imports, bins=bins, weights=s.samples, color=BLUE, edgecolor="white", linewidth=0.5)
ax.set_xscale("log")
ax.set_xlim(0.8, 2000)   # a handful of extreme outliers would otherwise stretch the axis
ax.set(xlabel="distinct imports per sample (log)", ylabel="samples",
       title="Set sizes: many samples import only 1-3 functions")
n = s.samples.sum()
small = s.loc[s.n_imports <= 3, "samples"].sum()
note(ax, f"{small:,} of {n:,} samples ({small / n:.0%}) have <= 3 imports\n"
         f"max {s.n_imports.max():,} imports ({s.loc[s.n_imports > 2000, 'samples'].sum()} samples > 2,000 not shown)")
fig.savefig(f"{D}/imports_per_sample.png")

# 4) Frequent-feature filter: effect on work vs. lost samples (two panels, no dual axis)
f = pd.read_csv(f"{D}/filter_thresholds.csv")
x = f.threshold * 100
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
a1.plot(x, f.removed_nnz_share * 100, color=BLUE, lw=2, marker="o", ms=5)
a1.set(xscale="log", xlabel="cut-off: drop features in > x % of samples", ylabel="% of all non-zeros removed",
       title="Work removed by the filter")
a2.plot(x, f.emptied_samples / n * 100, color=BLUE, lw=2, marker="o", ms=5)
a2.set(xscale="log", xlabel="cut-off: drop features in > x % of samples", ylabel="% of samples left empty",
       title="Samples losing all features")
for a in (a1, a2):
    a.set_xticks(x, [f"{v:g}" for v in x])
fig.tight_layout()
fig.savefig(f"{D}/filter_thresholds.png")

# 5) Family sizes (rank plot)
fam = pd.read_csv(f"{D}/family_sizes.csv")
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.loglog(np.arange(1, len(fam) + 1), fam.samples, color=BLUE, lw=2)
ax.set(xlabel="family rank", ylabel="samples", title="Family sizes (AVClass)")
note(ax, f"{len(fam):,} families, {(fam.samples >= 100).sum()} with >= 100 samples\nlargest: "
         + ", ".join(f"{a} {v:,}" for a, v in zip(fam.avclass[:3], fam.samples[:3])))
fig.savefig(f"{D}/family_sizes.png")

print("plots written to", D)
