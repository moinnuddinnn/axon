"""Train on all 60,000 MNIST images and score the official test set once."""
import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter

import axon
from split_mnist import PIXEL, dataset


class Images:
    """Keep the IDX bytes compact and expand only the requested image."""
    def __init__(self, raw):
        self.raw = memoryview(raw)[16:]
        if len(self.raw) % 784:
            raise ValueError("incomplete image")

    def __len__(self):
        return len(self.raw) // 784

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * 784
        pixels = [PIXEL[v] for v in self.raw[start:start+784]]
        return [[pixels[i:i+28] for i in range(0, 784, 28)]]


def split(root, name):
    raw, groups = dataset(root, name)
    images = Images(raw)
    labels = [-1] * len(images)
    for digit, indices in enumerate(groups):
        for i in indices:
            labels[i] = digit
    if len(images) != (60000 if name == "train" else 10000) or -1 in labels:
        raise ValueError("incomplete MNIST split")
    return images, labels


def network():
    return axon.Sequential([
        axon.Conv2D(1, 16, 5, stride=2, activation="relu"),
        axon.MaxPool2D(2), axon.Flatten(),
        axon.Dense(64, activation="relu"), axon.Dense(10, activation="softmax")
    ], seed=42)


def evaluate(model, images, labels, batch):
    correct = 0
    for start in range(0, len(images), batch):
        block = [images[i] for i in range(start, min(start+batch, len(images)))]
        scores = model.predict(block)
        for row, label in zip(scores, labels[start:start+batch], strict=True):
            if len(row) != 10 or not all(map(isfinite, row)):
                raise ValueError("invalid predictions")
            correct += row.index(max(row)) == label
    return correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("epochs and batch must be positive")
    root = Path.home()/".cache/axon/mnist"
    root.mkdir(parents=True, exist_ok=True)
    train, labels = split(root, "train")
    model = network()
    for epoch in range(1, args.epochs+1):
        start = perf_counter()
        loss = model.train(train, labels, batch=args.batch, lr=0.002 if epoch <= 4 else 0.0005,
                           optimizer="adam")
        if not isfinite(loss):
            raise ValueError("nonfinite training loss")
        print(f"epoch {epoch}/{args.epochs} loss {loss:.6f} {perf_counter()-start:.1f}s", flush=True)
    if args.save:
        model.save(args.save)
    test, targets = split(root, "t10k")
    hits = evaluate(model, test, targets, args.batch)
    print(f"MNIST test {hits}/{len(test)} ({hits/len(test):.2%})")


if __name__ == "__main__":
    main()
