"""Summary table + figures from scaling_benchmark.py's runs.csv.

    .venv/bin/python plot_scaling.py results/scaling

Writes into <dir>:
  summary.csv                    median over repeats for every configuration, with
                                 speedup, parallel efficiency and throughput
  figures/strong_scaling.png     runtime and speedup vs number of executors
  figures/data_scaling.png       runtime and throughput vs data size

Definitions (the usual ones from parallel computing):
  speedup(c)    = T(c_min) / T(c)    how many times faster than the smallest run
  ideal speedup = c / c_min          doubling executors halves the time
  efficiency    = speedup / ideal    1.0 = perfect; lower = time lost to overhead
                                     (task scheduling, shuffles, stragglers, JVM startup)
  throughput    = rows processed / runtime
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Same validated palette as plot_temporal.py (categorical slots in fixed order)
S1, S2 = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
JOB_COLOR = {"preprocess": S1, "temporal": S2}
JOB_LABEL = {"preprocess": "Preprocessing (JSONL → Parquet)", "temporal": "Temporal regression"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def summarize(runs):
    """Median of each (experiment, job, cores, fraction) over its repeats."""
    ok = runs[runs.status == "ok"].copy()
    cols = ["wall_s", "app_s", "rows_in", "tasks", "input_gb", "output_gb", "shuffle_read_gb",
            "shuffle_write_gb", "spill_disk_gb", "task_time_s", "cpu_time_s", "gc_time_s"]
    keys = ["experiment", "job", "cores", "fraction"]
    s = ok.groupby(keys)[cols].median().reset_index()
    s["repeats"] = ok.groupby(keys).size().to_numpy()
    s["wall_min"] = ok.groupby(keys)["wall_s"].min().to_numpy()
    s["wall_max"] = ok.groupby(keys)["wall_s"].max().to_numpy()

    # The full-data, max-cores point is shared: it's the right end of the strong-scaling
    # curve and also the 100% point of the data-scaling curve.
    if (s.experiment == "data").any():
        top = s.cores.max()
        shared = s[(s.experiment == "strong") & (s.cores == top) & (s.fraction == 1.0)].copy()
        shared["experiment"] = "data"
        s = pd.concat([s, shared[~shared.job.isin(s[(s.experiment == "data") & (s.fraction == 1.0)].job)]])

    s["throughput_rows_per_s"] = (s.rows_in / s.wall_s).round(0)
    s["speedup"] = s["ideal_speedup"] = s["efficiency"] = float("nan")
    st = s.experiment == "strong"
    for job in s[st].job.unique():
        m = st & (s.job == job)
        base = s[m].sort_values("cores").iloc[0]
        s.loc[m, "speedup"] = (base.wall_s / s.loc[m, "wall_s"]).round(2)
        s.loc[m, "ideal_speedup"] = (s.loc[m, "cores"] / base.cores).round(2)
        s.loc[m, "efficiency"] = (s.loc[m, "speedup"] / s.loc[m, "ideal_speedup"]).round(2)
    return s.sort_values(["experiment", "job", "cores", "fraction"]).reset_index(drop=True)


def fig_strong(runs, s, out):
    st = s[s.experiment == "strong"]
    if st.empty:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for job in st.job.unique():
        d = st[st.job == job].sort_values("cores")
        raw = runs[(runs.experiment == "strong") & (runs.job == job) & (runs.status == "ok")]
        c = JOB_COLOR.get(job, TEXT2)
        a1.plot(raw.cores, raw.wall_s / 60, "o", ms=4, color=c, alpha=0.35, mec="none")   # each repeat
        a1.plot(d.cores, d.wall_s / 60, "-o", color=c, ms=6, mec="white", mew=1, label=JOB_LABEL.get(job, job))
        a2.plot(d.cores, d.speedup, "-o", color=c, ms=6, mec="white", mew=1, label=JOB_LABEL.get(job, job))
        last = d.iloc[-1]
        a2.annotate(f"{last.efficiency:.0%} eff.", (last.cores, last.speedup), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    cores = sorted(st.cores.unique())
    a2.plot(cores, [c / cores[0] for c in cores], "--", color=TEXT2, lw=1.2, label="Ideal (linear)")
    a1.set(xlabel="Executors (1 core, 1.8 GB each)", ylabel="Runtime (minutes)", xticks=cores, ylim=(0, None))
    a1.set_title("Runtime on full data (17.2M reviews)", loc="left", fontweight="bold")
    a2.set(xlabel="Executors (1 core, 1.8 GB each)", ylabel=f"Speedup vs. {cores[0]} executors", xticks=cores,
           ylim=(0, None))
    a2.set_title("Strong scaling: speedup", loc="left", fontweight="bold")
    a1.legend(loc="upper right")
    a2.legend(loc="upper left")
    a1.text(0.99, 0.02, "faint dots: individual repeats", transform=a1.transAxes, ha="right",
            fontsize=8, color=TEXT2)
    fig.savefig(os.path.join(out, "strong_scaling.png"))
    plt.close(fig)
    print("wrote strong_scaling.png")


def fig_data(runs, s, out):
    ds = s[s.experiment == "data"]
    if ds.empty:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for job in ds.job.unique():
        d = ds[ds.job == job].sort_values("fraction")
        c = JOB_COLOR.get(job, TEXT2)
        a1.plot(d.rows_in / 1e6, d.wall_s / 60, "-o", color=c, ms=6, mec="white", mew=1,
                label=JOB_LABEL.get(job, job))
        a2.plot(d.rows_in / 1e6, d.throughput_rows_per_s / 1e3, "-o", color=c, ms=6, mec="white", mew=1,
                label=JOB_LABEL.get(job, job))
    n = int(ds.cores.max())
    a1.set(xlabel="Reviews processed (millions)", ylabel="Runtime (minutes)", ylim=(0, None), xlim=(0, None))
    a1.set_title(f"Runtime vs. data size ({n} executors)", loc="left", fontweight="bold")
    a2.set(xlabel="Reviews processed (millions)", ylabel="Throughput (thousand reviews / s)",
           ylim=(0, None), xlim=(0, None))
    a2.set_title("Throughput: higher = better use of the cluster", loc="left", fontweight="bold")
    a1.legend(loc="upper left")
    fig.savefig(os.path.join(out, "data_scaling.png"))
    plt.close(fig)
    print("wrote data_scaling.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results/scaling")
    a = p.parse_args()
    runs = pd.read_csv(os.path.join(a.results, "runs.csv"))
    s = summarize(runs)
    s.to_csv(os.path.join(a.results, "summary.csv"), index=False)
    print(s[["experiment", "job", "cores", "fraction", "repeats", "wall_s", "speedup", "efficiency",
             "throughput_rows_per_s", "input_gb", "shuffle_write_gb", "spill_disk_gb"]].to_string(index=False))
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    fig_strong(runs, s, out)
    fig_data(runs, s, out)


if __name__ == "__main__":
    main()
