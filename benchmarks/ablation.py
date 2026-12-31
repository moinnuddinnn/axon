"""Full-resolution class-incremental replay ablations on MNIST and Fashion-MNIST."""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
import struct
from time import perf_counter
from urllib.request import urlopen

import axon
from retention import balanced_draw
from split_mnist import BASE, HASHES, PIXEL
from summarize_mnist import metrics

FASHION = {
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}
ORDERS = ("0123456789", "8967452301", "4501892367")
METHODS = ("sequential", "random", "balanced", "similarity", "conflict",
           "no_conflict", "no_distance", "no_coverage", "hybrid32", "hybrid80")
FIELDS = "dataset seed order method final incoming forgetting select_ms update_ms peak_mib".split()
FIELDS += [f"s{s}t{t}" for s in range(1, 6) for t in range(1, s+1)]


def fetch(root, dataset, name):
    folder = root / dataset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    base, hashes = ((BASE, HASHES) if dataset == "mnist" else
                    ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/", FASHION))
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(base+name, timeout=120) as response:
            raw = response.read(30000000)
    if sha256(raw).hexdigest() != hashes[name]:
        raise ValueError(f"invalid dataset checksum: {path}")
    if not path.exists():
        path.write_bytes(raw)
    return gzip.decompress(raw)


def data(root, dataset, split):
    images = fetch(root, dataset, split+"-images-idx3-ubyte.gz")
    labels = fetch(root, dataset, split+"-labels-idx1-ubyte.gz")
    n = 60000 if split == "train" else 10000
    if (struct.unpack(">4I", images[:16]) != (2051, n, 28, 28)
            or struct.unpack(">2I", labels[:8]) != (2049, n)
            or len(images) != 16+n*784 or len(labels) != 8+n):
        raise ValueError("invalid IDX data")
    groups = [[] for _ in range(10)]
    for i, y in enumerate(labels[8:]):
        groups[y].append(i)
    return images, groups


def image(raw, i):
    return list(map(PIXEL.__getitem__, raw[16+784*i:16+784*(i+1)]))


def choose(net, batch, pool, method, rng):
    if method not in METHODS:
        raise ValueError("unknown replay method")
    if method == "sequential":
        return []
    if len(pool) != 80:
        raise ValueError("expected an 80-row pool")
    if method == "random":
        return rng.sample(pool, 16)
    if method == "balanced":
        return balanced_draw(pool, 16, rng)
    import numpy as np
    rows = [x for x, _ in batch]
    features = [s.features for s in pool]
    hidden = np.asarray(net.encode(rows+features))
    keys = hidden[len(rows):]
    norms = np.linalg.norm(keys, axis=1)
    query = hidden[:len(rows)].mean(axis=0)
    if not np.all(norms) or not np.linalg.norm(query):
        raise ValueError("undefined cosine")
    unit = keys/norms[:, None]
    ids = np.argsort(-(unit @ query), kind="stable")[:80 if method == "hybrid80" else 32]
    if method == "similarity":
        return [pool[i] for i in ids[:16]]
    conflict = np.zeros(len(ids))
    if method != "no_conflict":
        # For softmax cross entropy, dW = (p - one_hot(y)) outer h.
        # Append one hidden coordinate for the bias derivative.
        inputs = rows + [features[i] for i in ids]
        labels = [y for _, y in batch] + [pool[i].label for i in ids]
        probs = np.asarray(net.predict(inputs))
        probs[np.arange(len(labels)), labels] -= 1
        h = np.vstack((hidden[:len(rows)], keys[ids]))
        h = np.column_stack((h, np.ones(len(h))))
        grad = probs[:len(rows)].T @ h[:len(rows)]
        errors, old = probs[len(rows):], h[len(rows):]
        den = np.linalg.norm(grad)*np.linalg.norm(errors, axis=1)*np.linalg.norm(old, axis=1)
        dots = ((errors @ grad)*old).sum(axis=1)
        conflict = -0.5*np.divide(dots, den, out=np.zeros_like(dots), where=den > 0)
    return greedy(pool, ids, unit, conflict, method)


def greedy(pool, ids, unit, conflict, method):
    import numpy as np
    order = np.argsort(-conflict, kind="stable")
    ids, gain = ids[order], conflict[order].copy()
    classes = np.array([pool[i].label for i in ids])
    counts = np.zeros(10)
    dist = np.zeros(len(ids))
    pair = None
    if method not in ("no_distance", "conflict"):
        dist.fill(1.)
        pair = np.clip((1-unit[ids] @ unit[ids].T)/2, 0, 1)
    result = []
    for _ in range(16):
        scores = gain + dist
        if method not in ("no_coverage", "conflict"):
            scores += 1/(1+counts[classes])
        best = scores.argmax()
        result.append(pool[ids[best]])
        gain[best] = -np.inf
        counts[classes[best]] += 1
        if pair is not None:
            dist = np.minimum(dist, pair[best])
    return result


def replay_indices(group, seed, label, budget):
    # Preserve Block 12's exact first 40 IDs and nest the larger pools.
    rng = Random(f"pool:{seed}:{label}")
    first = rng.sample(group, 40)
    if budget == 80:
        return first
    used = set(first)
    rest = [i for i in group if i not in used]
    rng.shuffle(rest)
    return first + rest[:budget//2-40]


def scaled_draw(pool, count, rng):
    if not pool or type(count) is not int or count < 1:
        raise ValueError("expected nonempty memory and positive replay count")
    # Exhaust the pool before starting another independent balanced draw.
    result = []
    while len(result) < count:
        result.extend(balanced_draw(pool, min(len(pool), count-len(result)), rng))
    return result


def run(job):
    import resource
    import sys
    dataset, seed, method, *scale = job
    budget, replay = scale or (80, 16)
    order = ORDERS[(seed-1) % len(ORDERS)]
    net = axon.ANN([784, 16, 10], task="multiclass", activation="tanh", seed=seed)
    rng = Random(f"draw:{seed}")
    matrix, pool = [], []
    selection = update = 0.
    steps = 0
    for stage in range(5):
        pair = list(map(int, order[2*stage:2*stage+2]))
        stream = [(i, y) for y in pair for i in TRAIN[1][y]]
        Random(f"stream:{seed}:{stage}").shuffle(stream)
        if stage and method != "sequential":
            pool = []
            past = list(map(int, order[:stage*2]))
            for i in range(budget):
                y = past[i % len(past)]
                pool.append(axon.ReplaySample(i, TRAIN[0][indices[y][i//len(past)]], y, 0.))
        if not stage:
            indices = [replay_indices(group, seed, y, budget)
                       for y, group in enumerate(TRAIN[1])]
        for start in range(0, len(stream), 128):
            batch = [(TRAIN[0][i], y) for i, y in stream[start:start+128]]
            t = perf_counter()
            if stage and scale:
                extra = scaled_draw(pool, replay, rng)
            else:
                extra = choose(net, batch, pool, method, rng) if stage else []
            u = perf_counter()
            net.train_batch([x for x, _ in batch]+[s.features for s in extra],
                            [y for _, y in batch]+[s.label for s in extra], lr=.003)
            if stage:
                selection += u-t
                update += perf_counter()-u
                steps += 1
        scores = []
        for j in range(stage+1):
            correct = []
            for y in map(int, order[2*j:2*j+2]):
                preds = net.predict([TEST[0][i] for i in TEST[1][y]])
                correct.extend(p.index(max(p)) == y for p in preds)
            scores.append(100*mean(correct))
        matrix.append(scores)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss/(1048576 if sys.platform == "darwin" else 1024)
    return [dataset, seed, order, method, *scale, *metrics(matrix), selection*1000/steps,
            update*1000/steps, peak, *(x for row in matrix for x in row)]


def prepare(root, name, split):
    raw, groups = data(root, name, split)
    return [image(raw, i) for i in range(sum(map(len, groups)))], groups


def main():
    global TRAIN, TEST
    import multiprocessing as mp
    import os
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/axon")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if "fork" not in mp.get_all_start_methods():
        parser.error("this benchmark requires fork and Unix resource accounting")
    from importlib.util import find_spec
    if not find_spec("numpy"):
        parser.error("install NumPy for the full benchmark")
    if args.workers < 1:
        parser.error("workers must be positive")
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        for name in ("mnist", "fashion"):
            TRAIN = prepare(args.data, name, "train")
            TEST = prepare(args.data, name, "t10k")
            jobs = [(name, seed, m) for seed in range(1, 7) for m in METHODS]
            with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as workers:
                for i, row in enumerate(workers.imap(run, jobs), 1):
                    writer.writerow(row)
                    out.flush()
                    if i % 10 == 0:
                        print(name, i, "/", len(jobs), flush=True)
            del TRAIN, TEST


if __name__ == "__main__":
    main()
