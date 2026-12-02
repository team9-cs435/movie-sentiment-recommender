"""Scaling benchmark: how do our Spark jobs speed up with more executors and more data?

This is a plain Python script (NOT run with spark-submit). It launches our real
pipeline jobs with spark-submit many times under different settings, times each
run, and reads Spark's event log afterwards to record how much data each run read,
shuffled and spilled. Results go to <out>/runs.csv, one row per run, and are
appended as they finish, so an interrupted benchmark can be resumed by rerunning
the same command (finished runs are skipped).

Two experiments:
  strong  Fixed data (100%), vary the number of executors (--cores 2,4,6,8,10).
          Ideal result: 2x the executors -> half the runtime ("linear speedup").
  data    Fixed executors (the largest --cores value), vary the data size
          (--fractions 0.01,0.1,0.25,0.5,1.0). Ideal result: runtime grows in
          proportion to data size, with a fixed startup overhead.

Jobs:
  preprocess  preprocess.py: raw JSONL (7.8 GB + 1.2 GB) -> cleaned Parquet.
              Output goes to a scratch HDFS dir, never over the real clean/ data.
  temporal    temporal_regression.py on the cleaned data (for data-scaling runs:
              on the cleaned *sample* written by the matching preprocess run).

On our cluster each Spark worker has exactly 1 core and 2 GB, and each executor
gets 1 core and 1800 MB, so "cores" = "executors" = "workers used".
`spark.cores.max` caps how many the job may take.

Usage:
  python scaling_benchmark.py                                # everything, ~1 h
  python scaling_benchmark.py --experiments data --fractions 0.01 --repeats 1   # smoke test
Then:  python plot_scaling.py results/scaling
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("PY", "/usr/local/python-env/py313/bin/python3")
MASTER = os.environ.get("SPARK_MASTER", "spark://rubens.cs.colostate.edu:30156")

# Same settings as run_preprocess.sh / run_temporal.sh, so timings match normal runs.
SUBMIT_CONFS = {
    "spark.pyspark.python": PY,
    "spark.sql.shuffle.partitions": "200",
    "spark.sql.files.maxPartitionBytes": "64m",
    # Event log = a JSON-lines record of every task; we parse it for I/O metrics.
    "spark.eventLog.enabled": "true",
    "spark.eventLog.compress": "false",
}

FIELDS = ["experiment", "job", "cores", "fraction", "repeat", "status", "wall_s", "app_s",
          "rows_in", "tasks", "stages", "input_gb", "output_gb", "shuffle_read_gb",
          "shuffle_write_gb", "spill_disk_gb", "task_time_s", "cpu_time_s", "gc_time_s",
          "app_id", "started"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", default="strong,data")
    p.add_argument("--jobs", default="preprocess,temporal")
    p.add_argument("--cores", default="2,4,6,8,10", help="executor counts for the strong-scaling runs")
    p.add_argument("--fractions", default="0.01,0.1,0.25,0.5,1.0", help="data fractions for data-scaling runs")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--raw", default="hdfs:///user/wilvalen/final_project/raw")
    p.add_argument("--clean", default="hdfs:///user/wilvalen/final_project/clean",
                   help="full cleaned data, input to the strong-scaling temporal runs")
    p.add_argument("--scratch", default="hdfs:///user/wilvalen/final_project/scaling_scratch",
                   help="HDFS dir for throwaway preprocess outputs (deleted at the end)")
    p.add_argument("--out", default=os.path.join(HERE, "results", "scaling"))
    p.add_argument("--eventlogs", default=os.path.join(HERE, "..", "..", "spark_eventlogs"),
                   help="local dir for Spark event logs (outside the repo: they are large)")
    p.add_argument("--keep-scratch", action="store_true", help="don't delete the scratch HDFS dir")
    return p.parse_args()


def frac_tag(f):
    return f"{f:g}".replace(".", "p")


def plan(args):
    """List every (experiment, job, cores, fraction, repeat) run, in a sensible order."""
    cores = [int(c) for c in args.cores.split(",")]
    fracs = [float(f) for f in args.fractions.split(",")]
    jobs = args.jobs.split(",")
    runs = []
    for rep in range(1, args.repeats + 1):
        if "strong" in args.experiments:
            for c in sorted(cores, reverse=True):       # fastest first: early sanity check
                for job in jobs:
                    runs.append(("strong", job, c, 1.0, rep))
        if "data" in args.experiments:
            for f in fracs:
                if f == 1.0 and "strong" in args.experiments:
                    continue                             # same config as strong @ max cores
                for job in jobs:                         # preprocess before temporal: temporal reads its output
                    runs.append(("data", job, max(cores), f, rep))
    return runs


def command(job, cores, fraction, args, local_out):
    """The spark-submit command line for one run."""
    cmd = ["spark-submit", "--master", MASTER, "--driver-memory", "4g", "--executor-memory", "1800m",
           "--conf", f"spark.cores.max={cores}",
           "--conf", f"spark.eventLog.dir=file://{os.path.abspath(args.eventlogs)}"]
    for k, v in SUBMIT_CONFS.items():
        cmd += ["--conf", f"{k}={v}"]
    tag = frac_tag(fraction)
    if job == "preprocess":
        cmd += [os.path.join(HERE, "preprocess.py"), "--data", args.raw, "--out", f"{args.scratch}/clean_{tag}"]
        if fraction < 1.0:
            cmd += ["--sample", str(fraction)]
    elif job == "temporal":
        # strong scaling reads the real full clean data; data scaling reads the
        # sample that the preprocess run for the same fraction just wrote
        data = args.clean if fraction == 1.0 else f"{args.scratch}/clean_{tag}"
        cmd += [os.path.join(HERE, "temporal_regression.py"), "--data", data, "--out", local_out]
    else:
        raise ValueError(job)
    return cmd


def eventlog_metrics(path):
    """Sum task-level metrics from one Spark event log (JSON lines)."""
    m = dict(tasks=0, stages=0, input=0, output=0, sr=0, sw=0, spill=0, run_ms=0, cpu_ns=0, gc_ms=0)
    start = end = None
    # Spark 4 writes each app's log as a directory of rolling files
    # (eventlog_v2_<app>/events_1_<app>, events_2_<app>, ...); older Spark, one file.
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "events_*")),
                       key=lambda p: int(os.path.basename(p).split("_")[1]))
    else:
        files = [path]
    lines = (line for fp in files for line in open(fp))
    for line in lines:
        e = json.loads(line)
        ev = e.get("Event")
        if ev == "SparkListenerApplicationStart":
            start = e["Timestamp"]
        elif ev == "SparkListenerApplicationEnd":
            end = e["Timestamp"]
        elif ev == "SparkListenerStageCompleted":
            m["stages"] += 1
        elif ev == "SparkListenerTaskEnd" and e.get("Task Metrics"):
            t = e["Task Metrics"]
            m["tasks"] += 1
            m["run_ms"] += t.get("Executor Run Time", 0)
            m["cpu_ns"] += t.get("Executor CPU Time", 0)
            m["gc_ms"] += t.get("JVM GC Time", 0)
            m["spill"] += t.get("Disk Bytes Spilled", 0)
            m["input"] += t.get("Input Metrics", {}).get("Bytes Read", 0)
            m["output"] += t.get("Output Metrics", {}).get("Bytes Written", 0)
            sr = t.get("Shuffle Read Metrics", {})
            m["sr"] += sr.get("Remote Bytes Read", 0) + sr.get("Local Bytes Read", 0)
            m["sw"] += t.get("Shuffle Write Metrics", {}).get("Shuffle Bytes Written", 0)
    gb = 1024 ** 3
    return {"app_s": round((end - start) / 1000, 1) if start and end else "",
            "tasks": m["tasks"], "stages": m["stages"],
            "input_gb": round(m["input"] / gb, 3), "output_gb": round(m["output"] / gb, 3),
            "shuffle_read_gb": round(m["sr"] / gb, 3), "shuffle_write_gb": round(m["sw"] / gb, 3),
            "spill_disk_gb": round(m["spill"] / gb, 3), "task_time_s": round(m["run_ms"] / 1000, 1),
            "cpu_time_s": round(m["cpu_ns"] / 1e9, 1), "gc_time_s": round(m["gc_ms"] / 1000, 1)}


def rows_in(job, log_text, local_out):
    """Rows processed, as reported by the job itself."""
    try:
        if job == "preprocess":
            i = log_text.index('"reviews_final"')
            return int(log_text[i:].split(":")[1].split(",")[0])
        with open(os.path.join(local_out, "temporal_metrics.json")) as f:
            return json.load(f)["n_reviews"]
    except (ValueError, OSError, KeyError):
        return ""


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    os.makedirs(args.eventlogs, exist_ok=True)
    runs_csv = os.path.join(args.out, "runs.csv")

    done = set()
    if os.path.exists(runs_csv):
        with open(runs_csv) as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    done.add((r["experiment"], r["job"], int(r["cores"]), float(r["fraction"]), int(r["repeat"])))
    else:
        with open(runs_csv, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    todo = [r for r in plan(args) if r not in done]
    print(f"{len(todo)} runs to do ({len(done)} already done) -> {runs_csv}", flush=True)
    env = dict(os.environ, PYSPARK_PYTHON=PY, PYSPARK_DRIVER_PYTHON=PY)

    for i, (exp, job, cores, frac, rep) in enumerate(todo, 1):
        name = f"{exp}_{job}_c{cores}_f{frac_tag(frac)}_r{rep}"
        local_out = os.path.join(args.out, "job_outputs", name)
        before = set(glob.glob(os.path.join(args.eventlogs, "*")))
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.time()
        proc = subprocess.run(command(job, cores, frac, args, local_out), cwd=HERE, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wall = round(time.time() - t0, 1)
        with open(os.path.join(args.out, "logs", name + ".log"), "w") as f:
            f.write(proc.stdout)

        row = {"experiment": exp, "job": job, "cores": cores, "fraction": frac, "repeat": rep,
               "status": "ok" if proc.returncode == 0 else f"exit {proc.returncode}",
               "wall_s": wall, "started": started, "rows_in": rows_in(job, proc.stdout, local_out)}
        new_logs = [p for p in set(glob.glob(os.path.join(args.eventlogs, "*"))) - before
                    if not p.endswith(".inprogress")]
        if new_logs:
            log = max(new_logs, key=os.path.getmtime)
            row["app_id"] = os.path.basename(log).replace("eventlog_v2_", "")
            row.update(eventlog_metrics(log))
        with open(runs_csv, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        shutil.rmtree(local_out, ignore_errors=True)     # temporal's CSVs aren't needed here
        print(f"[{i}/{len(todo)}] {name:<40} {row['status']:<7} wall {wall:7.1f}s  "
              f"rows {row['rows_in']}  shuffle {row.get('shuffle_write_gb', '?')} GB", flush=True)

    if not args.keep_scratch:
        subprocess.run(["hdfs", "dfs", "-rm", "-r", "-f", "-skipTrash", args.scratch],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
