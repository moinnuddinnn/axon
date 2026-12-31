"""Keep stored replay keys valid while adapting a classifier."""
from pathlib import Path
from tempfile import TemporaryDirectory

import axon


def main():
    net = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
    old = [[1, .1], [.8, .2], [.1, 1], [.2, .8]]
    labels = [0, 0, 1, 1]
    for _ in range(25):
        net.train_batch(old, labels, lr=.01)
    keys = net.encode(old)
    net.freeze(0)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "encoder.ann"
        net.save(path)
        net = axon.load(path)

    print("Trainable parameters:", net.trainable_parameter_count(), "/", net.parameter_count())
    before = net.parameters()
    losses = [net.train_batch(old + [[.7, .7]], labels + [2], lr=.01)
              for _ in range(50)]
    assert net.encode(old) == keys
    assert net.parameters()[24:] != before[24:]
    print("Replay embeddings unchanged. Classifier updated.")
    print(f"Mixed batch loss: {losses[0]:.5f} -> {losses[-1]:.5f}")


if __name__ == "__main__":
    main()
