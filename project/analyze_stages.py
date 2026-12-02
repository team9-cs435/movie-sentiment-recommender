"""Where does the time go? Per-stage breakdown of the scaling-benchmark runs.

Spark splits each job into stages; a stage can't finish until its slowest task does.
This reads the Spark event logs written by scaling_benchmark.py and, for every run,
records each stage's wall time and the spread of its task times. Two signs that a
stage won't speed up with more executors:
  skew      max task >> median task: one oversized partition sets the pace
  overhead  stage time >> (sum of task times / executors): time spent waiting, not
            computing (scheduling, locality wait, small tasks)

    python analyze_stages.py results/scaling      # -> results/scaling/stage_breakdown.csv
"""
import argparse
import glob
import json
import os

import pandas as pd


def stages_of(log_dir):
    """Per-stage stats for one application's event log directory."""
    info, tasks, sql_desc, stage_sql = {}, {}, {}, {}
    files = sorted(glob.glob(os.path.join(log_dir, "events_*")), key=lambda p: int(os.path.basename(p).split("_")[1]))
    for fp in files:
        for line in open(fp):
            e = json.loads(line)
            ev = e.get("Event", "")
            if ev.endswith("SQLExecutionStart"):
                # e.g. "parquet at NativeMethodAccessorImpl.java:0" or "count at ..."
                sql_desc[e["executionId"]] = e.get("description", "").split(" at ")[0]
            elif ev == "SparkListenerJobStart":
                sid = e.get("Properties", {}).get("spark.sql.execution.id")
                for s in e["Stage IDs"]:
                    stage_sql[s] = int(sid) if sid is not None else None
            elif ev == "SparkListenerTaskEnd":
                ti = e["Task Info"]
                tasks.setdefault(e["Stage ID"], []).append((ti["Finish Time"] - ti["Launch Time"]) / 1000)
            elif ev == "SparkListenerStageCompleted":
                s = e["Stage Info"]
                if "Submission Time" in s and "Completion Time" in s:
                    info[s["Stage ID"]] = (s["Number of Tasks"], (s["Completion Time"] - s["Submission Time"]) / 1000)
    rows = []
    for sid, (n, dur) in info.items():
        t = pd.Series(tasks.get(sid, [0.0]))
        sql = stage_sql.get(sid)
        rows.append({"stage": sid, "sql_execution": sql, "operation": sql_desc.get(sql, ""), "tasks": n,
                     "stage_s": dur, "task_sum_s": t.sum(), "task_median_s": t.median(), "task_max_s": t.max()})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results/scaling")
    p.add_argument("--eventlogs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                                       "spark_eventlogs"))
    a = p.parse_args()
    runs = pd.read_csv(os.path.join(a.results, "runs.csv"))
    runs = runs[(runs.status == "ok") & runs.app_id.notna()]
    rows = []
    for r in runs.itertuples():
        d = os.path.join(a.eventlogs, "eventlog_v2_" + r.app_id)
        if not os.path.isdir(d):
            continue
        for s in stages_of(d):
            rows.append({"experiment": r.experiment, "job": r.job, "cores": r.cores, "fraction": r.fraction,
                         "repeat": r.repeat, **s})
    df = pd.DataFrame(rows)
    df["skew"] = (df.task_max_s / df.task_median_s.where(df.task_median_s > 0)).round(1)
    # time the stage would take if its work were spread perfectly over all executors
    df["ideal_stage_s"] = (df.task_sum_s / df.cores).round(1)
    df.round(2).to_csv(os.path.join(a.results, "stage_breakdown.csv"), index=False)

    # console: the stages that matter most at the largest executor count, across executor counts
    st = df[(df.experiment == "strong") & (df.repeat == 1)]
    for job in st.job.unique():
        d = st[st.job == job]
        top = d[d.cores == d.cores.max()].nlargest(5, "stage_s").stage
        piv = d[d.stage.isin(top)].pivot_table(index=["stage", "operation"], columns="cores", values="stage_s")
        extra = d[(d.cores == d.cores.max()) & d.stage.isin(top)].set_index(["stage", "operation"])[
            ["tasks", "task_median_s", "task_max_s", "skew", "ideal_stage_s"]]
        print(f"\n{job}: stage wall time (s) by executor count; task stats at {d.cores.max()} executors")
        print(piv.join(extra).round(1).to_string())
    print(f"\nwrote {os.path.join(a.results, 'stage_breakdown.csv')} ({len(df)} stage rows)")


if __name__ == "__main__":
    main()
