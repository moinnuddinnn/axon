"""Compare 1.3.0 pixel recursion with row conversion on identical RGB batches."""
from math import prod
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import _axon_cnn
from cnn_cifar10 import network
from cpu_compare import fixture


# Frozen AXON 1.3.0 reference for paired measurements.
def recursive(images):
    shape = []
    flat = []

    def visit(node, depth):
        if depth == 4:
            flat.append(float(node))
            return
        if isinstance(node, (str, bytes)) or not len(node):
            raise ValueError("expected nonempty NCHW data")
        if len(shape) == depth:
            shape.append(len(node))
            if prod(shape) > 50_000_000:
                raise ValueError("batch too large")
        if len(node) != shape[depth]:
            raise ValueError("ragged NCHW batch")
        for child in node:
            visit(child, depth+1)

    try:
        visit(images, 0)
    except TypeError as exc:
        raise ValueError("expected a numeric NCHW batch") from exc
    return tuple(shape), flat


def main():
    x, y = fixture()
    methods = [recursive, _axon_cnn._batch]
    if recursive(x) != methods[1](x):
        raise ValueError("input mismatch")
    models = [network(), network()]
    packing = [[], []]
    training = [[], []]
    for trial in range(11):
        losses = []
        for i in (trial % 2, 1 - trial % 2):
            with patch.object(_axon_cnn, "_batch", methods[i]):
                start = perf_counter_ns()
                methods[i](x)
                packed = perf_counter_ns()
                loss = models[i].train(x, y, shuffle=False, batch=len(x), lr=.01)
                end = perf_counter_ns()
            losses.append(loss)
            if trial >= 2:
                packing[i].append((packed-start)/1e6)
                training[i].append((end-packed)/1e6)
        if losses[0] != losses[1]:
            raise ValueError("training loss mismatch")
    if models[0].predict(x) != models[1].predict(x):
        raise ValueError("prediction mismatch")
    for label, samples in (("pack", packing), ("SGD step including pack", training)):
        old, new = map(median, samples)
        print(f"{label}: {old:.3f} -> {new:.3f} ms ({old/new:.2f}x)")


if __name__ == "__main__":
    main()
