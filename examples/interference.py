"""Compare two examples' parameter gradients without taking a training step."""
from math import hypot

import axon


def cosine(a, b):
    norm = hypot(*a) * hypot(*b)
    if norm == 0:
        raise ValueError("Gradient direction is undefined at zero norm")
    return sum(x * y for x, y in zip(a, b)) / norm


def main():
    net = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
    old = [[1, .1], [.8, .2], [.1, 1], [.2, .8]]
    labels = [0, 0, 1, 1]
    for _ in range(25):
        net.train_batch(old, labels, lr=.01)

    before = net.parameters()
    current = net.gradients([[.7, .7]], [2])
    scores = [cosine(current, net.gradients([x], [y]))
              for x, y in zip(old, labels)]
    print("Parameters:", net.parameter_count())
    for i, value in enumerate(scores):
        print(f"Old ID {i}: gradient cosine {value:+.4f}")
    print("Most opposed direction:", min(range(len(scores)), key=scores.__getitem__))
    assert before == net.parameters()


if __name__ == "__main__":
    main()
