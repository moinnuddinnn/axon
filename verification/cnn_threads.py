"""CPU float64 parity on RGB workloads above the four-thread threshold."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

import ann
import axon


def compare(actual, expected):
    if isinstance(actual, bytes):
        actual = memoryview(actual).cast("d").tolist()
    a = torch.tensor(actual, dtype=torch.float64).flatten()
    b = expected.detach().flatten()
    torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
    return a.numel(), (a-b).abs().max().item()


def kernels():
    checks = []
    for stride, n in ((1, 11), (2, 41)):
        x = torch.randn(n, 3, 32, 32, requires_grad=True)
        w = torch.randn(16, 3, 3, 3, requires_grad=True)
        b = torch.randn(16, requires_grad=True)
        y = F.conv2d(x, w, b, stride=stride, padding=1).relu()
        dy = torch.randn_like(y)
        y.backward(dy)
        config = (16, 3, 3, stride, stride, 1, 1, 1)
        args = (x.flatten().tolist(), tuple(x.shape), config, w.flatten().tolist(), b.tolist())
        signal = dy.flatten().tolist()
        reference = None
        for threads in ("1", "2", "4"):
            with patch.dict(os.environ, AXON_NUM_THREADS=threads):
                result = (ann._spatial(*args), *ann._spatial(*args, signal))
            if reference is None:
                reference = result
            elif result != reference:
                raise AssertionError(f"thread-dependent output or gradient at stride {stride}")
            for actual, target in zip(result, (y, x.grad, w.grad, b.grad), strict=True):
                checks.append(compare(actual, target))
    return checks


def parameters(model):
    values = []
    for _, weights, bias in model._ops:
        if weights is not None:
            values.extend(weights + bias)
    return values + model._dense.parameters()


def training(folder):
    def build():
        return axon.Sequential([
            axon.Conv2D(3, 16, 3, padding=1, activation="relu"),
            axon.BatchNorm2D(16), axon.AvgPool2D(8), axon.Flatten(),
            axon.Dense(10, activation="softmax")
        ], seed=42)

    models = {count: build() for count in ("1", "4")}
    images = torch.randn(11, 3, 32, 32).tolist()
    for model in models.values():
        model.predict(images)
    p = torch.tensor(parameters(models["1"]), requires_grad=True)
    mean, var = torch.zeros(16), torch.ones(16)
    opt = torch.optim.AdamW([p], lr=.003, weight_decay=.03)

    def logits(x, train):
        w, b, scale, shift, a, d = p.split([432, 16, 16, 16, 2560, 10])
        features = F.conv2d(x, w.view(16, 3, 3, 3), b, padding=1).relu()
        z = F.batch_norm(features, mean, var, scale, shift, train)
        return F.linear(F.avg_pool2d(z, 8).flatten(1), a.view(10, 256), d)

    checks = []
    for step in range(3):
        x = torch.randn(11, 3, 32, 32)
        labels = torch.randint(10, (11,))
        opt.zero_grad()
        loss = F.cross_entropy(logits(x, True), labels)
        loss.backward()
        opt.step()
        with torch.no_grad():
            predictions = logits(x, False).softmax(1)
        images = x.tolist()
        reference = None
        for count, model in models.items():
            with patch.dict(os.environ, AXON_NUM_THREADS=count):
                if step == 2:
                    path = folder / f"resume-{count}.axon"
                    model.save(path)
                    models[count] = model = axon.load(path)
                value = model.train(images, labels.tolist(), batch=11, shuffle=False,
                                    lr=.003, optimizer="adamw", weight_decay=.03)
                actual = (value, parameters(model), *model._norms[1][2:], model.predict(images))
            if reference is None:
                reference = actual
            elif actual != reference:
                raise AssertionError(f"thread-dependent training at step {step+1}")
            for a, b in zip(actual, (loss, p, mean, var, predictions), strict=True):
                checks.append(compare(a, b))
    return checks


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        for name, checks in (("RGB kernels", kernels()), ("AdamW + BatchNorm", training(Path(tmp)))):
            print(f"{name}: {sum(n for n, _ in checks)} values matched, "
                  f"max absolute error {max(e for _, e in checks):.3g}")
