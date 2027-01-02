"""CPU float64 reference using identical explicit masks in both frameworks."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
import axon


def check():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rate = .375
    net = axon.Sequential([axon.Conv2D(1, 3, 1), axon.Dropout2D(rate),
                           axon.Flatten(), axon.Dense(2, activation="softmax")])
    x = torch.randn(4, 1, 2, 2, dtype=torch.float64)
    y = torch.tensor([0, 1, 1, 0])
    net.predict(x.tolist())

    def params():
        _, w, b = net._ops[0]
        return torch.tensor(w + b + net._dense.parameters(), dtype=torch.float64)

    rng = Random(0)
    rng.setstate(net._drop_rng.getstate())
    p = params().requires_grad_()
    for step in range(5):
        if step == 2:
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"cnn.axon"
                net.save(path)
                net = axon.load(path)
        keep = torch.tensor([rng.random() >= rate for _ in range(12)]).view(4,3,1,1)
        w,b,a,d = p.split([3,3,24,2])
        z = F.conv2d(x, w.view(3,1,1,1), b)
        masked = z*keep/(1-rate)
        scores = F.linear(masked.flatten(1), a.view(2,12), d)
        loss = F.cross_entropy(scores, y)
        loss.backward()
        actual = net.train(x.tolist(), y.tolist(), lr=.02, shuffle=False)
        torch.testing.assert_close(actual, loss.item(), rtol=1e-10, atol=1e-12)
        p = (p-.02*p.grad).detach().requires_grad_()
        torch.testing.assert_close(params(), p.detach(), rtol=1e-10, atol=1e-12)
        if net._drop_rng.getstate() != rng.getstate():
            raise AssertionError("mask stream diverged")
    print("Dropout2D: 5 losses and 160 updated parameter values matched PyTorch")


if __name__ == "__main__":
    check()
