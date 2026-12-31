"""Paired replay-ratio and memory sweep on the full Block 12 streams."""
import argparse
import csv
import math
import multiprocessing as mp
from pathlib import Path
from statistics import mean, stdev

import ablation as ab
from report_ablation import validate

BUDGETS = (80, 160, 640)
COUNTS = (16, 32, 64, 128)
DATASETS = ("mnist", "fashion")
FIELDS = ab.FIELDS[:4]+["budget", "replay"]+ab.FIELDS[4:]


def jobs(dataset):
    return [(dataset, seed, "balanced", b, n)
            for seed in range(1, 7) for b in BUDGETS for n in COUNTS]


def sweep(args):
    if "fork" not in mp.get_all_start_methods() or args.workers < 1:
        raise ValueError("use Linux and a positive worker count")
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        for name in DATASETS:
            ab.TRAIN = ab.prepare(args.data, name, "train")
            ab.TEST = ab.prepare(args.data, name, "t10k")
            with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
                for i, result in enumerate(pool.imap(ab.run, jobs(name)), 1):
                    writer.writerow(result)
                    out.flush()
                    if i % 12 == 0:
                        print(name, i, "/", len(jobs(name)), flush=True)
            del ab.TRAIN, ab.TEST


def read(path):
    ref = validate(Path(__file__).resolve().parents[1]/"verification"/"ablation.csv")
    expected = {job for name in DATASETS for job in jobs(name)}
    results = {}
    with open(path, newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != FIELDS:
            raise ValueError("unexpected fields")
        for row in reader:
            d, seed, method = row["dataset"], int(row["seed"]), row["method"]
            b, n = int(row["budget"]), int(row["replay"])
            key = d, seed, method, b, n
            if key not in expected or row["order"] != ab.ORDERS[(seed-1) % 3]:
                raise ValueError(f"duplicate or unexpected trial {key}")
            expected.remove(key)
            v = {k: float(row[k]) for k in FIELDS[6:]}
            if not all(math.isfinite(x) for x in v.values()):
                raise ValueError("nonfinite measurement")
            if min(v[k] for k in ("select_ms", "update_ms", "peak_mib")) < 0:
                raise ValueError("invalid resources")
            matrix = [[v[f"s{i}t{j}"] for j in range(1, i+1)] for i in range(1, 6)]
            if any(not 0 <= x <= 100 for stage in matrix for x in stage):
                raise ValueError("score outside percentage range")
            for field, value in zip(("final", "incoming", "forgetting"), ab.metrics(matrix)):
                if not math.isclose(v[field], value, abs_tol=1e-9):
                    raise ValueError(f"inconsistent {field} in {key}")
            baseline = ref[d, seed, method]
            fields = FIELDS[-15:] if (b, n) == (80, 16) else ["s1t1"]
            if any(v[k] != baseline[k] for k in fields):
                raise ValueError(f"Block 12 control mismatch for {key}")
            results[d, b, n, seed] = v
    if expected:
        raise ValueError("incomplete trial grid")
    return results


def report(path):
    results = read(path)
    print("144 trials validated. All 12 Block 12 control matrices matched.")
    for d in DATASETS:
        print(d, "| paired changes from 8:1 at the same capacity")
        print("slots ratio   final ± SD   incoming  forgetting   delta ± SD    ms/step")
        for b in BUDGETS:
            for n in COUNTS:
                rows = [results[d, b, n, i] for i in range(1, 7)]
                scores = [r["final"] for r in rows]
                diff = [x-results[d, b, 16, i]["final"] for i, x in enumerate(scores, 1)]
                new, drop = [mean(r[k] for r in rows) for k in ("incoming", "forgetting")]
                ms = mean(r["select_ms"]+r["update_ms"] for r in rows)
                print(f"{b:5} {128//n:3}:1 {mean(scores):6.2f} ± {stdev(scores):4.2f}"
                      f" {new:9.2f} {drop:10.2f}  {mean(diff):+6.2f} ± {stdev(diff):4.2f} {ms:8.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon")
    parser.add_argument("--workers", type=int, default=2)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="run trials and create a new CSV")
    mode.add_argument("--report", type=Path, help="validate and summarize an existing CSV")
    args = parser.parse_args()
    if args.out:
        sweep(args)
    report(args.report or args.out)
