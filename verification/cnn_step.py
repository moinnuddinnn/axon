"""Compare multi-step CNN training against CPU PyTorch, including biases."""
from pathlib import Path
from tempfile import TemporaryDirectory
import axon
import torch
from torch.nn import functional as F
from axon import Sequential, Conv2D, MaxPool2D, AvgPool2D, Flatten, Dense


def check(kind):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Sequential([Conv2D(1, 2, 3, padding=1, activation="relu"),
                        MaxPool2D(2), Conv2D(2, 3, 2), AvgPool2D(2),
                        Flatten(), Dense(4, activation="softmax")])
    x = torch.randn(3, 1, 8, 8, dtype=torch.float64)
    labels = [0, 2, 1]
    model.predict(x.tolist())

    def params():
        values = []
        for _, w, b in model._ops:
            if w is not None:
                values.extend(w)
                values.extend(b)
        return torch.tensor(values + model._dense.parameters(), dtype=torch.float64)

    p = params().requires_grad_()
    decay = 0.03 if kind == "adamw" else 0.
    optimizer = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam,
                 "adamw": torch.optim.AdamW}[kind]([p], lr=.003, weight_decay=decay)
    for step in range(5):
        if step == 2:
            with TemporaryDirectory() as folder:
                path = Path(folder)/"resume.axon"
                model.save(path)
                model = axon.load(path)
        optimizer.zero_grad()
        x = torch.randn_like(x)
        w, b, v, c, a, d = p.split([18, 2, 24, 3, 12, 4])
        z = F.max_pool2d(F.conv2d(x, w.view(2,1,3,3), b, padding=1).relu(), 2)
        f = F.avg_pool2d(F.conv2d(z, v.view(3,2,2,2), c), 2).flatten(1)
        loss = F.cross_entropy(F.linear(f, a.view(4,3), d), torch.tensor(labels))
        loss.backward()
        optimizer.step()
        actual = model.train(x.tolist(), labels, batch=3, lr=.003, shuffle=False,
                             optimizer=kind, weight_decay=decay)
        torch.testing.assert_close(actual, loss.item(), atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(params(), p.detach(), atol=1e-12, rtol=1e-10)
    print(f"{kind}: 5 losses and {5*p.numel()} parameter values matched PyTorch")


if __name__ == "__main__":
    for kind in ("sgd", "adam", "adamw"):
        check(kind)
