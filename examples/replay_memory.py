"""Run twice with the same checkpoint path and a running local Ket server."""
import argparse
from pathlib import Path
from uuid import uuid4

import axon


def seed(path):
    net = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
    rows = [[1, .1], [.8, .2], [.1, 1], [.2, .8]]
    labels = [0, 0, 1, 1]
    for _ in range(25):
        net.train_batch(rows, labels, lr=.01)
    net.freeze(0)
    name = uuid4().hex[:12]
    memory = axon.ReplayMemory(net, name, create=True)
    for row, label in zip(rows, labels):
        memory.add(row, label)
    net.save(path)
    path.with_suffix(".name").write_text(name)
    print("Stored 4 examples in", memory.name)


def resume(path):
    net = axon.load(path)
    memory = axon.ReplayMemory(net, path.with_suffix(".name").read_text().strip())
    query = [.7, .7]
    before = net.encode([query])
    loss, hits = memory.train_step(query, 2, k=2, lr=.01)
    assert len(hits) == 2 and net.encode([query]) == before
    print("Recovered IDs:", [s.id for s in hits])
    print("Recovered labels:", [s.label for s in hits])
    print("Pre-update loss:", loss)
    net.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="dedicated demo directory")
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "replay.ann"
    if checkpoint.exists():
        resume(checkpoint)
    else:
        seed(checkpoint)
