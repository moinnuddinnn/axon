"""Two-stage MNIST, one shared Ket collection per paired seed."""
import argparse
from pathlib import Path
from random import Random
from statistics import mean

from axon import CNNReplayMemory, Sequential, Conv2D, MaxPool2D, Flatten, Dense
from cnn_mnist import sample
from forgetting import server


def accuracy(model, images, labels):
    scores = model.predict(images)
    return 100*mean(row.index(max(row)) == y for row, y in zip(scores, labels, strict=True))


def trial(client, seed, train, test):
    X, y = train
    T, labels = test
    # sample() groups digits in numeric order, 50 train and 20 test per digit.
    assert max(y[:250]) < 5 <= min(y[250:])
    assert max(labels[:100]) < 5 <= min(labels[100:])
    ids = []
    baseline = None
    for method in ("sequential", "random", "nearest"):
        model = Sequential([Conv2D(1,6,3,stride=2,activation="relu"), MaxPool2D(2),
                            Flatten(), Dense(10,activation="softmax")], seed=seed)
        model.train(X[:250], y[:250], epochs=5, batch=16, lr=.08)
        before = accuracy(model,T[:100],labels[:100])
        memory = CNNReplayMemory(model, f"split_{seed}", create=not ids, client=client)
        if not ids:
            baseline = model._dense.parameters()
            ids = [memory.add(X[i],y[i]) for i in range(0,250,5)]
        assert baseline == model._dense.parameters()
        order_rng, draw = Random(seed), Random(seed+100)
        for _ in range(3):
            order = list(range(250,500))
            order_rng.shuffle(order)
            for start in range(0,len(order),16):
                batch = order[start:start+16]
                selected = None if method == "nearest" else (
                    draw.choices(ids,k=len(batch)) if method == "random" else [])
                _, used = memory.train_batch([X[i] for i in batch],[y[i] for i in batch],
                                             ids=selected,lr=.08)
                if len(used) != (0 if method == "sequential" else len(batch)):
                    raise RuntimeError("unmatched replay budget")
        old = accuracy(model,T[:100],labels[:100])
        new = accuracy(model,T[100:],labels[100:])
        yield method, (before, old, new, (old+new)/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ket", type=Path, required=True)
    args = parser.parse_args()
    train, test = sample("train",50), sample("t10k",20)
    results = {}
    print("seed method before old new balanced (%)")
    with server(args.ket) as client:
        for seed in (41,42,43):
            for method, metrics in trial(client,seed,train,test):
                print(seed, method, *metrics, flush=True)
                results.setdefault(method, []).append(metrics)
    for method, rows in results.items():
        print("mean", method, *(round(mean(v),2) for v in zip(*rows)))


if __name__ == "__main__":
    main()
