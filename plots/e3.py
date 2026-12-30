"""E3 plots and summary tables from the raw measurements in results/e3/ (experiments/e3_scaling.sh).

Usage:
    docker compose exec spark-master python3 plots/e3.py

Author: Jiří Kantor (xkanto16)
"""
import os

import numpy as np
import pandas as pd

from style import BLUE, INK2, SERIES, plt

D = "results/e3"
ALL = 377387   # samples with imports; --n 400000 means all of them
pd.set_option("display.width", 250)

# a) runtime vs number of samples (standard cluster: 2 executors x 2 cores)
size = pd.read_csv(f"{D}/size/runs.csv")
assert (size.executors == 2).all() and (size.cores == 4).all()
size["n_samples"] = size.n.clip(upper=ALL)
s = (size.groupby("n_samples")
     .agg(runs=("seed", "count"), after_filter=("samples", "mean"), lsh_input=("lsh_input", "mean"),
          edges=("edges", "mean"), seconds_mean=("seconds", "mean"), seconds_std=("seconds", "std"),
          prep_seconds_mean=("prep_seconds", "mean"), shuffle_gib_mean=("shuffle_write", lambda v: v.mean() / 2**30)))
s.round(3).to_csv(f"{D}/summary_size.csv")
print(s.round(2).to_string())

# shuffle size is in summary_size.csv (and the report table), the figure shows runtime only
fig, a1 = plt.subplots(figsize=(5, 3.6))
x = s.index.to_numpy()
a1.errorbar(x, s.seconds_mean, yerr=s.seconds_std, fmt="o-", color=BLUE, lw=2, ms=5, capsize=3, label="LSH join")
for power, label in [(1, "~ n"), (2, "~ n²")]:   # reference growth anchored at the smallest size
    a1.plot(x, s.seconds_mean.iloc[0] * (x / x[0]) ** power, ls=":", color=INK2, lw=1)
    a1.annotate(label, (x[-1], s.seconds_mean.iloc[0] * (x[-1] / x[0]) ** power), color=INK2,
                xytext=(4, 0), textcoords="offset points", va="center")
a1.set(xscale="log", yscale="log", xlabel="samples (log)", ylabel="join runtime (s, mean ± std, log)",
       title="E3: LSH join runtime vs data size (2 × 2 cores)")
a1.set_ylim(top=s.seconds_mean.iloc[0] * (x[-1] / x[0]) ** 2 * 1.5)
a1.set_xticks(x, [f"{v // 1000}k" for v in x])
a1.minorticks_off()
fig.savefig(f"{D}/e3_size.png")

# b) speed-up vs number of 1-core executors on 100k samples; speed-up per seed = T(1) / T(p) of the same variant
VARIANTS = [("executors", "AQE coalescing on (default)", ""),
            ("executors_no_coalesce", "AQE coalescing off", "_no_coalesce")]   # second one: experiments/e3_no_coalesce.sh


def speedup(sub):
    ex = pd.read_csv(f"{D}/{sub}/runs.csv")
    assert (ex.cores == ex.executors).all() and set(ex.executors) == {1, 2, 3, 4}
    t1 = ex[ex.executors == 1].set_index("seed").seconds
    ex["speedup"] = ex.seed.map(t1) / ex.seconds
    # total task time of each run (all stages); runs are appended in runs.csv order and stage ids restart per run
    tk = pd.read_csv(f"{D}/{sub}/tasks.csv")
    tk["run"] = (tk.stage.diff() < 0).cumsum()
    ex["task_s"] = tk.groupby("run").duration_ms.sum().to_numpy() / 1000   # length mismatch raises
    # tasks of the join stage (the only stage that both reads and writes shuffle, holds the slowest task)
    st = pd.read_csv(f"{D}/{sub}/stages.csv").query("shuffle_read > 0 and shuffle_write > 0")[["seed", "task_max_ms", "tasks"]]
    ex = ex.merge(st, left_on=["seed", "slowest_stage_task_max_ms"], right_on=["seed", "task_max_ms"], validate="1:1")
    assert len(ex) == 12
    e = (ex.groupby("executors")
         .agg(runs=("seed", "count"), seconds_mean=("seconds", "mean"), seconds_std=("seconds", "std"),
              speedup_mean=("speedup", "mean"), speedup_std=("speedup", "std"),
              shuffle_gib_mean=("shuffle_write", lambda v: v.mean() / 2**30),
              slowest_task_s=("slowest_stage_task_max_ms", lambda v: v.mean() / 1000),
              join_tasks=("tasks", "mean"), task_s=("task_s", "mean")))
    e["efficiency"] = e.speedup_mean / e.index
    return e


fig, ax = plt.subplots(figsize=(5, 3.6))
p = np.arange(1, 5)
ax.plot(p, p, ls=":", color=INK2, lw=1, label="ideal")
for (sub, label, suffix), color, dy in zip(VARIANTS, SERIES, (-10, 10)):
    if not os.path.exists(f"{D}/{sub}/runs.csv"):
        continue
    e = speedup(sub)
    e.round(3).to_csv(f"{D}/summary_executors{suffix}.csv")
    print(label); print(e.round(2).to_string())
    tasks = f"{e.join_tasks.min():.0f}–{e.join_tasks.max():.0f}" if e.join_tasks.nunique() > 1 else f"{e.join_tasks.iloc[0]:.0f}"
    ax.errorbar(p, e.speedup_mean, yerr=e.speedup_std, fmt="o-", color=color, lw=2, ms=5, capsize=3,
                label=f"{label}, {tasks} join tasks")
    for pi, sp, t in zip(p, e.speedup_mean, e.seconds_mean):
        ax.annotate(f"{t:.0f} s", (pi, sp), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="top" if dy < 0 else "bottom", color=INK2, fontsize=8)
ax.set(xlabel="executors (1 core each)", ylabel="speed-up T(1) / T(p)", xticks=p, yticks=p,
       title="E3: speed-up of the LSH join (100k samples)")
ax.set_ylim(0.6, 4.3)
ax.legend(loc="upper left", fontsize=8)
fig.savefig(f"{D}/e3_speedup.png")
print("plots written to", D)
