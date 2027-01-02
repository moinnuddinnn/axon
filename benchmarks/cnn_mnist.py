"""Small balanced MNIST experiment, separate official train/test splits."""
from pathlib import Path
from random import Random
from split_mnist import dataset, PIXEL
from axon import Sequential, Conv2D, MaxPool2D, Flatten, Dense


def sample(split, per_digit):
    root = Path.home()/".cache/axon/mnist"
    root.mkdir(parents=True, exist_ok=True)
    images, ids = dataset(root, split)
    rng = Random(42)
    X, y = [], []
    for digit, indices in enumerate(ids):
        for idx in rng.sample(indices, per_digit):
            start = 16 + 784*idx
            pixels = [PIXEL[v] for v in images[start:start+784]]
            X.append([[pixels[i:i+28] for i in range(0, 784, 28)]])
            y.append(digit)
    return X, y


def main():
    X, y = sample("train", 100)
    test, labels = sample("t10k", 20)
    model = Sequential([Conv2D(1, 6, 3, stride=2, activation="relu"),
                        MaxPool2D(2), Flatten(), Dense(10, activation="softmax")], seed=42)

    def accuracy():
        scores = model.predict(test)
        return sum(row.index(max(row)) == label for row, label in zip(scores, labels, strict=True))/len(labels)

    print(f"Before: {accuracy():.1%}")
    model.train(X, y, epochs=5, batch=32, lr=0.1, verbose=True)
    print(f"After: {accuracy():.1%}")


if __name__ == "__main__":
    main()
