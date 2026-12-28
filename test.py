import random
import tempfile
from pathlib import Path
import ann

X, y = [[0,0],[0,1],[1,0],[1,1]], [0,1,1,0]
net = ann.ANN([2,8,1])
net.train(X,y,epochs=1000,lr=.05)
assert [round(p) for p in net.predict(X)] == y
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)/"model.bin"
    net.save(path)
    assert ann.load(path).predict(X) == net.predict(X)

random.seed(0)
pts, lab = [], []
for c, (cx, cy) in enumerate([(0, 0), (3, 3), (0, 3)]):
    for _ in range(50):
        pts.append([random.gauss(cx, .4), random.gauss(cy, .4)]); lab.append(c)
m = ann.ANN([2, 16, 3], activation="relu")
m.train(pts, lab, epochs=200)
acc = sum(max(range(3), key=p.__getitem__) == c for p, c in zip(m.predict(pts), lab)) / len(lab)
print("multiclass accuracy", acc); assert acc > .95

xs = [[i / 50] for i in range(-50, 51)]
r = ann.ANN([1, 16, 16, 1])
loss = r.train(xs, [x[0] ** 2 for x in xs], epochs=500)
print("regression mse", loss); assert loss < .01

for bad in (lambda: ann.ANN([2]), lambda: net.predict([[1]]), lambda: net.train(X, [0])):
    try: bad(); raise SystemExit("expected error")
    except ValueError as e: print("ok:", e)
