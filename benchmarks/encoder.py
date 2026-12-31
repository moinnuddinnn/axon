"""Block 09. Compare a trainable encoder against Block 08 frozen checkpoints."""
import argparse
import csv
import math
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import axon
from _axon_replay import _rank_suffix, _diversify
from forgetting import METHODS, accuracy, server
from split_mnist import dataset, pool_for, step, subset
from summarize_mnist import metrics, read

REF = Path(__file__).resolve().parents[1] / "verification"


def unit(vector):
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("expected a finite nonzero embedding")
    return [v/norm for v in vector]


class RefreshIndex:
    """Private to one model and task. Always refresh before retrieval."""
    def __init__(self, pool, collection=None):
        self.pool = pool
        self.collection = collection
        self.ids = []

    def search(self, model, rows):
        keys = model.encode([x for x, _ in self.pool])
        query = unit([mean(col) for col in zip(*model.encode(rows))])
        ranked = []
        for i, (key, pair) in enumerate(zip(keys, self.pool, strict=True)):
            score = math.fsum(a*b for a, b in zip(unit(key), query, strict=True))
            ranked.append(axon.ReplaySample(i, *pair, score))
        ranked.sort(key=lambda hit: -hit.score)
        if self.collection is not None:
            for i, key in enumerate(keys):
                if i == len(self.ids):
                    self.ids.append(self.collection.insert(key))
                else:
                    self.collection.update(self.ids[i], key, title="", tag="")
            hits = self.collection.search(query, k=len(keys))
            if [h.id for h in hits] != [self.ids[s.id] for s in ranked]:
                raise RuntimeError("Ket and refreshed local rankings disagree")
            if any(abs(h.score-s.score) > 1e-10 for h, s in zip(hits, ranked)):
                raise RuntimeError("Ket and refreshed cosine scores disagree")
        return ranked


def trial(client, seed, train, tests, folder, budget, lr, frozen, methods=METHODS):
    first = axon.ANN([784, 32, 10], activation="tanh", task="multiclass", seed=seed)
    x, y = zip(*(train[0]+train[1]))
    first.train(list(x), list(y), epochs=5, batch=16, lr=.003)
    first.freeze(0)
    head = first.trainable_parameter_count()
    path = folder / "initial.ann"
    first.save(path)
    models = {m: axon.load(path) for m in methods}
    if not frozen:
        for model in models.values():
            model.unfreeze(0)
    rng = Random(f"random:{seed}")
    for task in range(5):
        if task:
            seen = 2*task
            stream = train[seen] + train[seen+1]
            Random(f"stream:{seed}:{task}").shuffle(stream)
            pool = pool_for(train, seen, budget)
            control = RefreshIndex(pool)
            indexes = {}
            for m in methods:
                if m in ("random", "sequential"):
                    continue
                collection = None
                if client is not None:
                    collection = client.create_collection(f"refresh_{seed}_{budget}_{task}_{m}", 32)
                indexes[m] = RefreshIndex(pool, collection)
            for i in range(0, len(stream), 8):
                batch = stream[i:i+8]
                rows, labels = map(list, zip(*batch))
                # Recreate the frozen ordering solely to pair random draws.
                if "random" in models:
                    random_batch = rng.sample(control.search(first, rows), 8)
                for method, model in models.items():
                    if method == "sequential":
                        extra = []
                    elif method == "random":
                        extra = random_batch
                    else:
                        candidates = indexes[method].search(model, rows)
                        if method == "similarity":
                            extra = candidates[:8]
                        elif method == "hybrid":
                            ranked = _rank_suffix(model, rows, labels, candidates[:16], 16, head)
                            extra = _diversify(model, ranked, 8)
                        elif method == "interference":
                            extra = _rank_suffix(model, rows, labels, candidates[:16], 8, head)
                        else:
                            raise ValueError("unknown replay method")
                    step(model, batch, extra, lr)
        for method, model in models.items():
            scores = [accuracy(model, test) for test in tests[:task+1]]
            yield dict(lr=lr, seed=seed, budget=budget, method=method, stage=task+1,
                       **{f"task{j+1}": a for j, a in enumerate(scores)}, average=mean(scores))


def compare(path, lr, frozen):
    _, reference = read(REF / ("mnist_base.csv" if lr == .003 else "mnist_fast.csv"),
                        expected_lr=lr, expected_seeds=range(1, 6))
    seeds, actual = read(path, expected_lr=lr, expected_seeds=range(1, 6))
    print("budget method         final   new    drop   paired final delta ± SD (pp)")
    for budget in (20, 80):
        for method in METHODS:
            scores, deltas = [], []
            for seed in seeds:
                key = budget, method, seed
                old, new = reference[key], actual[key]
                if old[1] != new[1] or (frozen and old != new):
                    raise ValueError(f"reference mismatch: {key}")
                scores.append(metrics([new[i] for i in range(1, 6)]))
                deltas.append(scores[-1][0] - mean(old[5]))
            final, new_score, drop = map(mean, zip(*scores))
            print(f"{budget:6} {method:13} {final:6.2f} {new_score:6.2f} {drop:6.2f}"
                  f" {mean(deltas):+7.2f} ± {stdev(deltas):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon/mnist")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, choices=(.003, .03), default=.003)
    parser.add_argument("--frozen", action="store_true", help="reproduce the original control")
    parser.add_argument("--ket", type=Path, help="also mirror and check every refresh in temporary Ket")
    args = parser.parse_args()
    args.data.mkdir(exist_ok=True, parents=True)
    data = dataset(args.data, "train")
    test = subset(dataset(args.data, "t10k"), "fixed-test")
    tests = [test[i]+test[i+1] for i in range(0, 10, 2)]
    fields = "lr seed budget method stage task1 task2 task3 task4 task5 average"
    from contextlib import nullcontext
    with args.out.open("x", newline="") as out, TemporaryDirectory() as tmp, (
            server(args.ket) if args.ket else nullcontext()) as client:
        writer = csv.DictWriter(out, fields.split(), lineterminator="\n")
        writer.writeheader()
        for seed in range(1, 6):
            train = subset(data, f"train:{seed}")
            for budget in (20, 80):
                writer.writerows(trial(client, seed, train, tests, Path(tmp), budget,
                                       args.lr, args.frozen))
                out.flush()
            print(f"Seed {seed}/5 complete", flush=True)
    compare(args.out, args.lr, args.frozen)


if __name__ == "__main__":
    main()
