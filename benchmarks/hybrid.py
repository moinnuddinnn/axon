"""Compare hybrid selection with paired controls from Blocks 09 and 10."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from encoder import REF, trial
from split_mnist import dataset, subset
from summarize_mnist import metrics, read


def controls(lr):
    suffix = "base" if lr == .003 else "fast"
    _, prior = read(REF / f"encoder_{suffix}.csv", expected_lr=lr, expected_seeds=range(1, 6))
    with (REF / f"retention_{suffix}.csv").open() as source:
        for r in csv.DictReader(source):
            if r["keep"] != "prefix" or r["draw"] != "balanced":
                continue
            if float(r["lr"]) != lr:
                raise ValueError("control rate mismatch")
            key = int(r["budget"]), "balanced", int(r["seed"])
            stage = int(r["stage"])
            if stage in prior[key]:
                raise ValueError("duplicate control")
            prior[key][stage] = [float(r[f"task{i}"]) for i in range(1, stage+1)]
    return prior


def summarize(rows, lr):
    refs = controls(lr)
    for budget in (20, 80):
        scores = []
        for seed in range(1, 6):
            group = [r for r in rows if r["seed"] == seed and r["budget"] == budget]
            if [r["stage"] for r in group] != [1, 2, 3, 4, 5]:
                raise ValueError("incomplete hybrid run")
            matrix = [[r[f"task{i}"] for i in range(1, r["stage"]+1)] for r in group]
            if matrix[0] != refs[budget, "random", seed][1]:
                raise ValueError("initial accuracy mismatch")
            scores.append(metrics(matrix))
        final, new, drop = zip(*scores)
        print(f"Budget {budget}: hybrid {mean(final):.2f} ± {stdev(final):.2f}%, "
              f"new {mean(new):.2f}%, forgetting {mean(drop):.2f} pp")
        for method in ("random", "balanced", "similarity", "interference"):
            delta = [x-mean(refs[budget, method, seed][5]) for seed, x in enumerate(final, 1)]
            print(f"  vs {method}: {mean(delta):+.2f} ± {stdev(delta):.2f} pp, "
                  f"{sum(d > 0 for d in delta)}/5 wins")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon/mnist")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    data = dataset(args.data, "train")
    test = subset(dataset(args.data, "t10k"), "fixed-test")
    tests = [test[i]+test[i+1] for i in range(0, 10, 2)]
    with TemporaryDirectory() as tmp, args.out.open("x", newline="") as out:
        fields = "lr seed budget method stage task1 task2 task3 task4 task5 average"
        writer = csv.DictWriter(out, fields.split(), lineterminator="\n")
        writer.writeheader()
        for lr in (.003, .03):
            rows = []
            for seed in range(1, 6):
                train = subset(data, f"train:{seed}")
                for budget in (20, 80):
                    rows.extend(trial(None, seed, train, tests, Path(tmp), budget,
                                      lr, False, methods=("hybrid",)))
                print(f"Rate {lr} seed {seed}/5", flush=True)
            writer.writerows(rows)
            out.flush()
            summarize(rows, lr)


if __name__ == "__main__":
    main()
