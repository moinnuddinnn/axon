"""Validate and summarize paired Split MNIST stage matrices."""
import csv
from collections import defaultdict
from statistics import mean, stdev
import sys

METHODS = ("sequential", "random", "similarity", "interference")


def metrics(matrix):
    final = matrix[-1]
    drop = mean(max(matrix[t][j] for t in range(j, 4)) - final[j] for j in range(4))
    return mean(final), mean(matrix[t][t] for t in range(1, 5)), drop


def read(path, *, expected_lr=None, expected_seeds=None):
    groups = defaultdict(dict)
    rates = set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rate = float(row["lr"])
            if rate not in (.003, .03) or (expected_lr is not None and rate != expected_lr):
                raise ValueError("unexpected learning rate")
            rates.add(rate)
            key = int(row["budget"]), row["method"], int(row["seed"])
            stage = int(row["stage"])
            if stage in groups[key] or not 1 <= stage <= 5:
                raise ValueError("invalid or duplicate stage")
            scores = [float(row[f"task{i}"]) for i in range(1, stage+1)]
            if any(not 0 <= x <= 100 for x in scores) or mean(scores) != float(row["average"]):
                raise ValueError("invalid stage accuracy")
            groups[key][stage] = scores
    if len(rates) != 1:
        raise ValueError("expected one learning rate per file")
    seeds = sorted({key[2] for key in groups})
    if expected_seeds is not None and seeds != list(expected_seeds):
        raise ValueError("unexpected seed set")
    if len(seeds) < 2 or set(groups) != {(b, m, s) for b in (20, 80) for m in METHODS for s in seeds}:
        raise ValueError("missing paired trials")
    if any(len(g) != 5 for g in groups.values()):
        raise ValueError("incomplete stage history")
    for seed in seeds:
        if len({g[1][0] for key, g in groups.items() if key[2] == seed}) != 1:
            raise ValueError("inconsistent initial scores")
        if groups[20, "sequential", seed] != groups[80, "sequential", seed]:
            raise ValueError("inconsistent control")
    return seeds, groups


def summarize(path):
    seeds, groups = read(path)
    print("Paired seeds:", len(seeds))
    print("budget method         final ± SD    new   drop   paired delta vs random ± SD   wins/ties/losses")
    for b in (20, 80):
        def results(method):
            return [metrics([groups[b, method, s][i] for i in range(1, 6)]) for s in seeds]
        baseline = results("random")
        for m in METHODS:
            scores = results(m)
            final, new, drop = zip(*scores)
            diff = [round(a[0]-r[0], 8) for a, r in zip(scores, baseline)]
            counts = (sum(x > 0 for x in diff), diff.count(0), sum(x < 0 for x in diff))
            print(f"{b:6} {m:13} {mean(final):5.2f} ± {stdev(final):4.2f} "
                  f"{mean(new):6.2f} {mean(drop):6.2f}  {mean(diff):+6.2f} ± {stdev(diff):4.2f}   {counts}")


if __name__ == "__main__":
    summarize(sys.argv[1])
