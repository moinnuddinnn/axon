"""Paired class-incremental experiment on synthetic Gaussian clusters."""
import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
from random import Random
import socket
from statistics import mean, stdev
import subprocess
from tempfile import TemporaryDirectory
import time
import tracemalloc

import axon

METHODS = ("sequential", "random", "similarity", "interference")
CENTERS = ((-1, -1), (1, -1), (-1, 1), (1, 1))


def dataset(seed, split, classes, count):
    rng = Random(f"{seed}:{split}")
    data = [([rng.gauss(mu, .45) for mu in CENTERS[y]], y)
            for y in classes for _ in range(count)]
    rng.shuffle(data)
    return data


def accuracy(net, data):
    predictions = net.predict([x for x, _ in data])
    return 100 * sum(p.index(max(p)) == y for p, (_, y) in zip(predictions, data)) / len(data)


@contextmanager
def server(binary):
    from ket import Client, TransportError
    with TemporaryDirectory() as root:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        client = Client(f"http://127.0.0.1:{port}")
        proc = subprocess.Popen([binary.resolve(), "serve", "--port", str(port)], cwd=root,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("temporary Ket server exited")
                try:
                    if client.health():
                        break
                except TransportError:
                    pass
                time.sleep(.05)
            else:
                raise TimeoutError("Ket startup timed out")
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def trial(seed, client, folder):
    old = dataset(seed, "old", (0, 1), 48)
    stream = dataset(seed, "new", (2, 3), 48)
    test_a = dataset(seed, "test-a", (0, 1), 200)
    test_b = dataset(seed, "test-b", (2, 3), 200)
    net = axon.ANN([2, 16, 4], task="multiclass", activation="tanh", seed=seed)
    x, y = zip(*old)
    net.train(list(x), list(y), epochs=10, batch=16, lr=.01)
    net.freeze(0)
    before = accuracy(net, test_a)
    checkpoint = folder / "start.ann"
    net.save(checkpoint)
    pool = [pair for label in (0, 1) for pair in
            [item for item in old if item[1] == label][:12]]
    name = f"seed{seed}"
    store = axon.ReplayMemory(net, name, create=True, client=client)
    for row, label in pool:
        store.add(row, label)
    order = list(METHODS)
    Random(f"order:{seed}").shuffle(order)
    results = []
    for method in order:
        model = axon.load(checkpoint)
        memory = (axon.ReplayMemory(model, name, client=client)
                  if method in ("similarity", "interference") else None)
        rng = Random(f"random:{seed}")
        options = dict(candidates=8) if method == "interference" else {}
        tracemalloc.start()
        try:
            start = time.perf_counter()
            for row, label in stream:
                if memory is None:
                    extra = rng.sample(pool, 2) if method == "random" else []
                    model.train_batch([row] + [x for x, _ in extra],
                                      [label] + [y for _, y in extra], lr=.01)
                else:
                    _, hits = memory.train_step(row, label, strategy=method, k=2, lr=.01,
                                                **options)
                    if len(hits) != 2:
                        raise RuntimeError("incomplete replay batch")
            elapsed = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        retained, new = accuracy(model, test_a), accuracy(model, test_b)
        results.append(dict(seed=seed, method=method, before=before, retained=retained,
                            forgetting=before-retained, new=new, balanced=(retained+new)/2,
                            ms_step=1000*elapsed/len(stream), python_peak_kib=peak/1024))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", type=Path, required=True, help="path to Ket executable")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("use at least two seeds")
    if args.out.exists():
        parser.error("choose a new output file")
    rows = []
    with server(args.ket) as client, TemporaryDirectory() as folder:
        for seed in range(1, args.seeds+1):
            rows.extend(trial(seed, client, Path(folder)))
            print(f"Seed {seed}/{args.seeds} complete", flush=True)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Means across seeds (balanced accuracy includes sample SD)")
    print("method          before   old   drop    new   balanced ± SD   ms/step  Python KiB")
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        av = {k: mean(r[k] for r in group) for k in group[0] if k != "method"}
        sd = stdev(r["balanced"] for r in group)
        print(f"{method:15} {av['before']:5.2f} {av['retained']:6.2f} {av['forgetting']:6.2f}"
              f" {av['new']:6.2f} {av['balanced']:7.2f} ± {sd:4.2f}"
              f" {av['ms_step']:8.3f} {av['python_peak_kib']:10.1f}")


if __name__ == "__main__":
    main()
