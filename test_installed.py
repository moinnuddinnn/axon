"""Run outside the source tree against an installed wheel."""
import tempfile
from pathlib import Path
import axon

data = axon.Dataset([[0],[1]]*20, ["no","yes"]*20)
model = axon.Classifier([8]).fit(data, epochs=100)
assert model.evaluate()["accuracy"] == 1
with tempfile.TemporaryDirectory() as root:
    path = Path(root)/"model.axon"
    model.save(path)
    assert axon.load(path).predict([[1],[0]]) == ["yes","no"]

# Exercise the packaged extension and replay module without installing Ket.
assert callable(axon.ReplayMemory)
net = axon.ANN([2, 4, 3], activation="tanh", task="multiclass")
net.freeze(0)
rows = [[1, .1], [.1, 1]]
keys = net.encode(rows)
before = net.parameters()
net.train_batch(rows, [0, 1])
assert keys == net.encode(rows) and net.parameters() != before
with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "frozen.ann"
    net.save(path)
    restored = axon.load(path)
    assert restored.frozen_layers() == [0] and restored.encode(rows) == keys
    assert restored.train_batch(rows, [1, 2]) == net.train_batch(rows, [1, 2])
    assert restored.parameters() == net.parameters()

# Require exact continuation on each packaged platform.
images = [[[[x, x], [x, x]]] for x in (-1., 1., .5)]
cnn = axon.Sequential([axon.Conv2D(1, 2, 1), axon.Dropout2D(.25), axon.MaxPool2D(2),
                       axon.Flatten(), axon.Dense(2, activation="softmax")])
cnn.train(images, [0, 1, 1], batch=2)
with tempfile.TemporaryDirectory() as root:
    path = Path(root)/"cnn.axon"
    cnn.save(path)
    restored = axon.load(path)
    assert cnn.predict(images) == restored.predict(images)
    assert cnn.train(images, [0,1,1], batch=2) == restored.train(images, [0,1,1], batch=2)
    assert cnn.predict(images) == restored.predict(images)
