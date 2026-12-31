"""Separate exemplar retention from minibatch sampling on Split MNIST."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import axon
from encoder import REF, RefreshIndex
from forgetting import accuracy
from split_mnist import dataset, pool_for, step, subset
from summarize_mnist import metrics, read


class Reservoir:
    """Algorithm R. Every observed row has the same inclusion probability."""
    def __init__(self, capacity, rng):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.rng = rng
        self.seen = 0
        self.rows = []

    def add(self, row):
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            slot = self.rng.randrange(self.seen)
            if slot < self.capacity:
                self.rows[slot] = row

    def shrink(self, capacity):
        if not 0 < capacity <= self.capacity:
            raise ValueError("expected a smaller positive quota")
        if len(self.rows) > capacity:
            self.rows = self.rng.sample(self.rows, capacity)
        self.capacity = capacity


class Balanced:
    """Uniform per-class reservoirs with nonincreasing quotas."""
    def __init__(self, capacity, rng):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.rng = rng
        self.groups = {}

    def add(self, row):
        label = row[1]
        if label not in self.groups:
            n = len(self.groups)+1
            if n > self.capacity:
                raise ValueError("need at least one slot per class")
            base, remainder = divmod(self.capacity, n)
            for i, group in enumerate(self.groups.values()):
                group.shrink(base + (i < remainder))
            self.groups[label] = Reservoir(base, self.rng)
        self.groups[label].add(row)

    @property
    def rows(self):
        return [row for group in self.groups.values() for row in group.rows]


def balanced_draw(samples, count, rng):
    """Take one per available class per round, without replacement."""
    if not 0 <= count <= len(samples):
        raise ValueError("invalid sample count")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.label].append(sample)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < count:
        labels = [label for label, group in groups.items() if group]
        rng.shuffle(labels)
        for label in labels[:count-len(chosen)]:
            chosen.append(groups[label].pop())
    return chosen


def run(train, tests, seed, budget, lr, folder):
    first = axon.ANN([784, 32, 10], task="multiclass", activation="tanh", seed=seed)
    x, y = zip(*(train[0]+train[1]))
    first.train(list(x), list(y), epochs=5, batch=16, lr=.003)
    first.freeze(0)
    path = folder / "initial.ann"
    first.save(path)
    buffers = {"reservoir": Reservoir(budget, Random(f"keep:{seed}")),
               "balanced": Balanced(budget, Random(f"keep:{seed}"))}
    models, draws = {}, {}
    for keep in ("prefix", *buffers):
        for draw in ("random", "balanced"):
            model = axon.load(path)
            model.unfreeze(0)
            models[keep, draw] = model
            draws[keep, draw] = Random(f"{draw}:{seed}")
    for task in range(5):
        stream = train[2*task]+train[2*task+1]
        Random(f"stream:{seed}:{task}").shuffle(stream)
        pools = {name: buf.rows for name, buf in buffers.items()}
        pools["prefix"] = pool_for(train, 2*task, budget) if task else []
        if task:
            for keep, pool in pools.items():
                if len(pool) != budget:
                    raise RuntimeError("underfilled memory at task boundary")
                index = RefreshIndex(pool)
                for i in range(0, len(stream), 8):
                    batch = stream[i:i+8]
                    # Preserve the Block 09 ordering for paired random draws.
                    candidates = index.search(first, [x for x, _ in batch])
                    for draw in ("random", "balanced"):
                        rng = draws[keep, draw]
                        replay = (rng.sample(candidates, 8) if draw == "random" else
                                  balanced_draw(candidates, 8, rng))
                        step(models[keep, draw], batch, replay, lr)
        for (keep, draw), model in models.items():
            scores = [accuracy(model, test) for test in tests[:task+1]]
            yield dict(seed=seed, lr=lr, budget=budget, keep=keep, draw=draw, stage=task+1,
                       classes=len({y for _, y in pools[keep]}), average=mean(scores),
                       **{f"task{i+1}": score for i, score in enumerate(scores)})
        # Admit each row once, after both policies finish the current task.
        if task < 4:
            for row in stream:
                for buf in buffers.values():
                    buf.add(row)


def summarize(rows, lr):
    _, control = read(REF / ("encoder_base.csv" if lr == .003 else "encoder_fast.csv"),
                      expected_lr=lr, expected_seeds=range(1, 6))
    groups = defaultdict(list)
    for row in rows:
        key = row["budget"], row["keep"], row["draw"], row["seed"]
        scores = [row[f"task{i}"] for i in range(1, row["stage"]+1)]
        if key[1:3] == ("prefix", "random"):
            if control[key[0], "random", key[3]][row["stage"]] != scores:
                raise ValueError(f"Block 09 control mismatch at {key}")
        groups[key].append(scores)
    print("All 50 Block 09 control rows matched")
    print("budget keep       draw       final ± SD    new   drop   paired delta ± SD (pp)")
    for budget, keep, draw in sorted({key[:3] for key in groups}):
        values, delta = [], []
        for seed in range(1, 6):
            values.append(metrics(groups[budget, keep, draw, seed]))
            delta.append(values[-1][0]-mean(control[budget, "random", seed][5]))
        final, new, drop = zip(*values)
        print(f"{budget:6} {keep:10} {draw:9} {mean(final):6.2f} ± {stdev(final):4.2f}"
              f" {mean(new):6.2f} {mean(drop):6.2f} {mean(delta):+7.2f} ± {stdev(delta):4.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon/mnist")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, choices=(.003, .03), default=.003)
    args = parser.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    train = dataset(args.data, "train")
    test = subset(dataset(args.data, "t10k"), "fixed-test")
    tests = [test[i]+test[i+1] for i in range(0, 10, 2)]
    rows = []
    with TemporaryDirectory() as tmp, args.out.open("x", newline="") as out:
        fields = "seed lr budget keep draw stage classes average task1 task2 task3 task4 task5"
        writer = csv.DictWriter(out, fields.split(), lineterminator="\n")
        writer.writeheader()
        for seed in range(1, 6):
            data = subset(train, f"train:{seed}")
            for budget in (20, 80):
                batch = list(run(data, tests, seed, budget, args.lr, Path(tmp)))
                writer.writerows(batch)
                rows.extend(batch)
            print(f"Seed {seed}/5 complete", flush=True)
    summarize(rows, args.lr)


if __name__ == "__main__":
    main()
