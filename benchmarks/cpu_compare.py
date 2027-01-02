"""Linux CPU comparison. Run with AXON and CPU PyTorch installed."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

BATCH = 64


def fixture():
    rng = Random(42)
    x = [[[[rng.uniform(-1, 1) for _ in range(32)] for _ in range(32)]
          for _ in range(3)] for _ in range(BATCH)]
    return x, [i % 10 for i in range(BATCH)]


def axon_ops(path):
    from importlib.metadata import version as installed
    from cnn_cifar10 import network
    model = network()
    x, y = fixture()
    single = x[:1]
    model.predict(single)
    _, w, b = model._ops[0]
    path.write_text(json.dumps(w + b + model._dense.parameters()))
    return (lambda: model.predict(single),
            lambda: model.train(x, y, batch=BATCH, shuffle=False, optimizer="sgd", lr=.01),
            installed("axon-nn"))


def torch_ops(path, threads):
    import torch
    from torch import nn
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    model = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1024, 64),
                          nn.ReLU(), nn.Linear(64, 10))
    values = torch.tensor(json.loads(path.read_text()))
    if values.numel() != sum(p.numel() for p in model.parameters()):
        raise ValueError("model layout changed")
    torch.nn.utils.vector_to_parameters(values, model.parameters())
    x, y = map(torch.tensor, fixture())
    single = x[:1]

    @torch.inference_mode()
    def predict():
        return model(single).softmax(1).tolist()

    def train():
        model.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(p.grad, alpha=-.01)
        return loss.item()

    return predict, train, torch.__version__


def sample(fn, loops, repeats):
    for _ in range(2):
        fn()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(loops):
            fn()
        times.append((perf_counter_ns()-start)/1e6/loops)
    return times


def worker(engine, threads, path, repeats):
    if engine == "axon":
        predict, train, version = axon_ops(path)
    else:
        predict, train, version = torch_ops(path, threads)
    before = predict()[0]
    latency = sample(predict, 20, repeats)
    loss = train()
    after = predict()[0]
    steps = sample(train, 1, repeats)
    peak = next(line for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("VmHWM:"))
    return dict(engine=engine, version=version, threads=threads, latency=latency,
                steps=steps, peak_mib=int(peak.split()[1])/1024,
                check=before + [loss] + after + predict()[0])


def verify(ref, actual):
    if len(ref) != 31 or len(actual) != 31 or any(
            not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 1e-11+1e-9*abs(b)
            for a, b in zip(actual, ref)):
        raise ValueError("prediction or training parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or args.repeats < 1:
        parser.error("requires Linux and positive repeats")
    if args.worker:
        engine, count, path = args.worker
        print(json.dumps(worker(engine, int(count), Path(path), args.repeats)))
        return
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    rows = []
    ref = None
    print("engine threads inference_ms train_images/s peak_MiB")
    with TemporaryDirectory() as tmp:
        for count in ("1", "2", "4"):
            for engine in ("axon", "torch"):
                env = dict(os.environ, AXON_NUM_THREADS=count, OMP_NUM_THREADS=count,
                           MKL_NUM_THREADS=count, OPENBLAS_NUM_THREADS=count)
                cmd = [sys.executable, __file__, "--worker", engine, count, tmp+"/weights",
                       "--out", str(args.out), "--repeats", str(args.repeats)]
                data = json.loads(subprocess.check_output(cmd, env=env, text=True))
                check = data.pop("check")
                if ref is None:
                    ref = check
                verify(ref, check)
                latency, steps = data.pop("latency"), data.pop("steps")
                print(engine, count, round(median(latency), 3), round(BATCH*1000/median(steps), 1),
                      round(data["peak_mib"], 1), flush=True)
                for i, (ms, step) in enumerate(zip(latency, steps, strict=True), 1):
                    rows.append(dict(**data, cpu=cpu, python=platform.python_version(),
                                     trial=i, inference_ms=ms, train_ms=step, batch=BATCH))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
