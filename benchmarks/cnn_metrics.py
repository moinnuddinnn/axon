"""Batched scoring for ten-class CNN benchmarks."""
from math import isfinite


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
