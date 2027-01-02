"""CPU float64 BatchNorm2D comparison, including continued training after reload."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
import ann
import axon


def close(actual, expected):
    if isinstance(actual, bytes):
        actual = list(memoryview(actual).cast("d"))
    torch.testing.assert_close(torch.tensor(actual, dtype=torch.float64).flatten(),
                               expected.detach().flatten(), rtol=1e-9, atol=1e-11)


def kernels():
    for shape in [(2,3,4,5), (1,2,2,3), (4,1,1,1)]:
        c = shape[1]
        for momentum in (0., .1, 1.):
            x = torch.randn(shape, requires_grad=True)
            g = torch.randn(c, requires_grad=True)
            b = torch.randn(c, requires_grad=True)
            mean, var = torch.randn(c), torch.rand(c)
            args = (x.flatten().tolist(), shape, g.tolist(), b.tolist(),
                    1e-5, momentum, mean.tolist(), var.tolist())
            y = F.batch_norm(x, mean, var, g, b, True, momentum)
            dy = torch.randn_like(y)
            y.backward(dy)
            out, m, v = ann._batchnorm(*args, True)
            dx, dg, db = ann._batchnorm(*args, True, dy.flatten().tolist())
            for a, ref in zip((out,m,v,dx,dg,db), (y,mean,var,x.grad,g.grad,b.grad)):
                close(a, ref)
            test, _, _ = ann._batchnorm(*args[:6], m, v, False)
            close(test, F.batch_norm(x, mean, var, g, b, False))


def network():
    model = axon.Sequential([axon.Conv2D(1,2,1), axon.BatchNorm2D(2),
                             axon.Flatten(), axon.Dense(3,activation="softmax")])
    x = torch.randn(4,1,2,2)
    labels = torch.tensor([0,1,2,1])
    model.predict(x.tolist())
    def params():
        values = []
        for _, w, b in model._ops:
            values.extend(w+b)
        return torch.tensor(values+model._dense.parameters())
    p = params().requires_grad_()
    mean, var = torch.zeros(2), torch.ones(2)
    for step in range(4):
        if step == 2:
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"cnn.axon"
                model.save(path)
                model = axon.load(path)
        x = torch.randn_like(x)
        w,b,g,t,a,d = p.split([2,2,2,2,24,3])
        z = F.conv2d(x,w.view(2,1,1,1),b)
        y = F.batch_norm(z,mean,var,g,t,True)
        loss = F.cross_entropy(F.linear(y.flatten(1),a.view(3,8),d),labels)
        loss.backward()
        actual = model.train(x.tolist(),labels.tolist(),shuffle=False,lr=.03)
        close(actual,loss)
        p = (p-.03*p.grad).detach().requires_grad_()
        close(params().tolist(),p)
        w,b,g,t,a,d = p.split([2,2,2,2,24,3])
        z = F.batch_norm(F.conv2d(x,w.view(2,1,1,1),b),mean,var,g,t,False)
        close(model.predict(x.tolist()),F.linear(z.flatten(1),a.view(3,8),d).softmax(1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    kernels()
    network()
    print("BatchNorm2D matched PyTorch across 9 kernel cases and 4 CNN updates")
