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
