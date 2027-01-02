"""CPU baseline on the official CIFAR-10 binary dataset."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

import axon
from cnn_metrics import evaluate

NAME = "cifar-10-binary.tar.gz"
URL = "https://cave.cs.toronto.edu/kriz/" + NAME
SIZE = 170052171
DIGEST = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
PIXEL = tuple(i/127.5 - 1 for i in range(256))
RECORD = 3073


def verify(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError(f"CIFAR-10 checksum mismatch for {path}")


def archive(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / NAME
    if path.exists():
        verify(path)
    else:
        print("Downloading", NAME, flush=True)
        with TemporaryDirectory(dir=root) as folder:
            temp = Path(folder) / NAME
            with urlopen(URL, timeout=120) as source, temp.open("wb") as dest:
                remaining = SIZE
                while remaining:
                    chunk = source.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError("truncated CIFAR-10 download")
                    dest.write(chunk)
                    remaining -= len(chunk)
            verify(temp)
            temp.replace(path)
    return path


class Images:
    def __init__(self, data):
        if not data or len(data) % RECORD:
            raise ValueError("invalid CIFAR-10 record length")
        self.data = memoryview(data)
        self.labels = list(self.data[::RECORD])
        if max(self.labels) > 9:
            raise ValueError("invalid CIFAR-10 label")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        start = RECORD*i + 1
        pixels = [PIXEL[v] for v in self.data[start:start+3072]]
        return [[pixels[j:j+32] for j in range(c, c+1024, 32)]
                for c in (0, 1024, 2048)]


def load(path):
    with tarfile.open(path, "r:gz") as tar:
        def read(name):
            member = tar.getmember("cifar-10-batches-bin/" + name + ".bin")
            if not member.isfile() or member.size != 10000*RECORD:
                raise ValueError(f"invalid CIFAR-10 batch {name}")
            with tar.extractfile(member) as stream:
                return stream.read()

        train = bytearray()
        for i in range(1, 6):
            train.extend(read(f"data_batch_{i}"))
        return Images(train), Images(read("test_batch"))


def network():
    return axon.Sequential([
        axon.Conv2D(3, 16, 3, stride=2, padding=1, activation="relu"),
        axon.MaxPool2D(2), axon.Flatten(),
        axon.Dense(64, activation="relu"), axon.Dense(10, activation="softmax")
    ], seed=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("epochs and batch must be positive")
    train, test = load(archive(Path.home()/".cache/axon/cifar10"))
    print(f"CIFAR-10 train {len(train)} test {len(test)}", flush=True)
    model = network()
    for epoch in range(1, args.epochs+1):
        start = perf_counter()
        loss = model.train(train, train.labels, batch=args.batch, lr=0.002, optimizer="adam")
        if not isfinite(loss):
            raise ValueError("nonfinite training loss")
        print(f"epoch {epoch}/{args.epochs} loss {loss:.6f} {perf_counter()-start:.1f}s", flush=True)
    if args.save:
        model.save(args.save)
    hits = evaluate(model, test, test.labels, args.batch)
    print(f"CIFAR-10 test {hits}/{len(test)} ({hits/len(test):.2%})")


if __name__ == "__main__":
    main()
