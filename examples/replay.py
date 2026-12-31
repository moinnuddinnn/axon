"""One replay update. Run with --ket to query a running local Ket server."""
import argparse
import math
from uuid import uuid4

import axon


def replay(use_ket=False):
    # One fixed output per class, including the class arriving later.
    net = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
    old = [[1, .1], [.8, .2], [.1, 1], [.2, .8]]
    labels = [0, 0, 1, 1]
    for _ in range(25):
        net.train_batch(old, labels, lr=.01)

    current = [[.7, .7]]
    keys = net.encode(old)
    query = net.encode(current)[0]
    if use_ket:
        from ket import Client
        name = "replay_" + uuid4().hex[:12]
        collection = Client().create_collection(name, len(query))
        print("Created Ket collection:", name)
        # Ket stores normalized keys. Keep the original examples separately.
        source = {collection.insert(key, title=str(i)): i for i, key in enumerate(keys)}
        selected = [source[h.id] for h in collection.search(query, k=2)]
    else:
        def similarity(i):
            dot = sum(x * y for x, y in zip(query, keys[i]))
            return dot / (math.hypot(*keys[i]) * math.hypot(*query))
        selected = sorted(range(len(old)), key=similarity, reverse=True)[:2]

    loss = net.train_batch(current + [old[i] for i in selected],
                           [2] + [labels[i] for i in selected])
    print("Replay IDs:", selected)
    print("Pre-update loss:", loss)
    # The encoder changed. Recompute keys before the next retrieval.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", action="store_true", help="create a persistent demo collection")
    replay(parser.parse_args().ket)
