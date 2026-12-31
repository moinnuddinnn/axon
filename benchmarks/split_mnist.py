"""Paired, budget-controlled class-incremental Split MNIST subset."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
import struct
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

import axon
from _axon_replay import _rank_conflicts
from forgetting import METHODS, accuracy, server

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
HASHES = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
}
PIXEL = tuple(i/255 for i in range(256))


def load(root, name):
    path = root / name
    if path.exists():
        data = path.read_bytes()
    else:
        print("Downloading", name, flush=True)
        with urlopen(BASE + name, timeout=90) as response:
            data = response.read(12000000)
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"MNIST checksum mismatch for {path}")
    if not path.exists():
        path.write_bytes(data)
    return gzip.decompress(data)


def dataset(root, split):
    images = load(root, split + "-images-idx3-ubyte.gz")
    labels = load(root, split + "-labels-idx1-ubyte.gz")
    n = 60000 if split == "train" else 10000
    if (struct.unpack(">4I", images[:16]) != (2051, n, 28, 28) or
            struct.unpack(">2I", labels[:8]) != (2049, n)):
        raise ValueError("invalid IDX header")
    ids = [[] for _ in range(10)]
    for i, y in enumerate(labels[8:]):
        ids[y].append(i)
    return images, ids


def subset(data, seed):
    images, ids = data
    rng = Random(seed)
    return [[([PIXEL[v] for v in images[16+i*784:16+(i+1)*784]], digit)
             for i in rng.sample(indices, 100)] for digit, indices in enumerate(ids)]


def pool_for(train, seen, budget):
    return [train[i % seen][i // seen] for i in range(budget)]


def step(model, batch, extra, lr):
    x, y = zip(*batch)
    model.train_batch(list(x)+[s.features for s in extra], list(y)+[s.label for s in extra],
                      lr=lr)


def trial(client, seed, train, tests, folder, budget, lr):
    initial = axon.ANN([784, 32, 10], activation="tanh", task="multiclass", seed=seed)
    x, y = zip(*(train[0]+train[1]))
    initial.train(list(x), list(y), epochs=5, batch=16, lr=.003)
    initial.freeze(0)
    path = folder / "initial.ann"
    initial.save(path)
    models = {m: axon.load(path) for m in METHODS}
    rng = Random(f"random:{seed}")
    timer = dict.fromkeys(METHODS, 0.)
    retrieval = 0.
    results = []
    for task in range(5):
        if task:
            seen = 2*task
            stream = train[seen] + train[seen+1]
            Random(f"stream:{seed}:{task}").shuffle(stream)
            collection = client.create_collection(f"s{seed}_b{budget}_t{task}", 32)
            pool = pool_for(train, seen, budget)
            keys = initial.encode([x for x, _ in pool])
            index = {collection.insert(key): pair for key, pair in zip(keys, pool)}
            for i in range(0, len(stream), 8):
                batch = stream[i:i+8]
                rows, labels = map(list, zip(*batch))
                start = perf_counter()
                query = [mean(col) for col in zip(*initial.encode(rows))]
                hits = collection.search(query, k=budget)
                if {h.id for h in hits} != set(index) or len(hits) != budget:
                    raise RuntimeError("Ket did not return the complete memory pool")
                samples = [axon.ReplaySample(h.id, *index[h.id], h.score) for h in hits]
                retrieval += perf_counter()-start
                for method, model in models.items():
                    start = perf_counter()
                    if method == "interference":
                        extra = _rank_conflicts(model, rows, labels, samples[:16], 8)
                    elif method == "similarity":
                        extra = samples[:8]
                    elif method == "random":
                        extra = rng.sample(samples, 8)
                    else:
                        extra = []
                    step(model, batch, extra, lr)
                    timer[method] += perf_counter()-start
        for method, model in models.items():
            scores = [accuracy(model, test) for test in tests[:task+1]]
            results.append(dict(lr=lr, seed=seed, budget=budget, method=method, stage=task+1,
                                **{f"task{j+1}": a for j, a in enumerate(scores)},
                                average=mean(scores), update_ms=timer[method]*1000,
                                search_ms=0 if method == "sequential" else retrieval*1000))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon/mnist")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--lr", type=float, choices=(.003, .03), default=.003)
    args = parser.parse_args()
    if args.seeds < 2 or args.out.exists():
        parser.error("use at least two seeds and a new CSV path")
    args.data.mkdir(exist_ok=True, parents=True)
    data = dataset(args.data, "train")
    test = subset(dataset(args.data, "t10k"), "fixed-test")
    tests = [test[i]+test[i+1] for i in range(0, 10, 2)]
    fields = "lr seed budget method stage task1 task2 task3 task4 task5 average update_ms search_ms"
    with server(args.ket) as client, TemporaryDirectory() as tmp, args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fields.split(), lineterminator="\n")
        writer.writeheader()
        for seed in range(1, args.seeds+1):
            train = subset(data, f"train:{seed}")
            for budget in (20, 80):
                writer.writerows(trial(client, seed, train, tests, Path(tmp), budget, args.lr))
                out.flush()
                print(f"Completed seed {seed}, budget {budget}", flush=True)


if __name__ == "__main__":
    main()
