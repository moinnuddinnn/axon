"""Exercise the public hybrid API against an isolated Ket server."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import axon
from forgetting import server


def check(client):
    model = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
    model.freeze(0)
    memory = axon.ReplayMemory(model, "hybrid", create=True, client=client)
    for x, label in [([1, .1], 0), ([.99, .1], 0), ([.2, 1], 1), ([.1, .9], 1)]:
        memory.add(x, label)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "net.ann"
        model.save(path)
        restored = axon.load(path)
        other = axon.ReplayMemory(restored, "hybrid", client=client)
        query = [.7, .7]
        opts = dict(strategy="hybrid", candidates=4, k=2)
        expected = memory.select(query, 2, **opts)
        if {s.label for s in expected} != {0, 1}:
            raise AssertionError("expected both old classes on this fixture")
        loss, selected = other.train_step(query, 2, **opts)
        reference = model.train_batch([query]+[s.features for s in expected],
                                      [2]+[s.label for s in expected])
        if selected != expected or loss != reference or restored.parameters() != model.parameters():
            raise AssertionError("checkpoint replay differs from explicit update")
        print("Hybrid replay matched the explicit update. IDs:", [s.id for s in selected])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", type=Path, required=True)
    with server(parser.parse_args().ket) as client:
        check(client)
