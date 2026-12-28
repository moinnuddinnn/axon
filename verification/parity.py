"""Run from repository root. Match the C probe against PyTorch autograd."""
import subprocess
import tempfile
from pathlib import Path
from collections import defaultdict
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
with tempfile.TemporaryDirectory() as tmp:
    exe = str(Path(tmp)/"probe")
    subprocess.run(["gcc","-O3","-std=c17","verification/probe.c","matrix.c",
                    "optimizer.c","-lm","-o",exe],check=True)
    lines = iter(subprocess.check_output([exe],text=True).splitlines())

def read():
    return torch.tensor([float(v) for v in next(lines).split()])

errors = defaultdict(float)
counts = defaultdict(int)
def check(key, expected):
    actual = read()
    expected = expected.detach().flatten()
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10,equal_nan=False,
                               msg=lambda msg: f"{task}/{act.__name__}/{name}/{step}/{key}: {msg}")
    errors[key] = max(errors[key],(actual-expected).abs().max().item())
    counts[key] += actual.numel()

O = torch.optim
optimizers = dict(adam=O.Adam,sgd=O.SGD,
    momentum=lambda p,lr: O.SGD(p,lr,momentum=.9),
    nesterov=lambda p,lr: O.SGD(p,lr,momentum=.9,nesterov=True),
    adagrad=lambda p,lr: O.Adagrad(p,lr,eps=1e-8),
    rmsprop=O.RMSprop,adamw=lambda p,lr: O.AdamW(p,lr,weight_decay=.01))
x = torch.tensor([[.2,.7],[-.6,.1],[.4,-.2]])
targets = torch.eye(3).flatten()
for task,n in [('binary',1),('multiclass',3),('regression',2)]:
    for act in [torch.tanh,torch.relu,torch.sigmoid]:
        for name, factory in optimizers.items():
            params = []
            initial = read()
            for layer in [torch.nn.Linear(2,9),torch.nn.Linear(9,5),torch.nn.Linear(5,n)]:
                params.extend(layer.parameters())
            torch.nn.utils.vector_to_parameters(initial,params)
            opt = factory(params,lr=.003)
            for step in range(3):
                opt.zero_grad()
                h = act(F.linear(x,*params[:2]))
                check("hidden1",h)
                h = act(F.linear(h,*params[2:4]))
                check("hidden2",h)
                z = F.linear(h,*params[4:])
                check("logits",z)
                y = targets[:3*n].reshape(3,n)
                if n==1:
                    output, loss = z.sigmoid(), F.binary_cross_entropy_with_logits(z,y)
                elif n==3:
                    output, loss = z.softmax(1), F.cross_entropy(z,y)
                else:
                    output, loss = z, F.mse_loss(z,y)
                check("output",output)
                check("loss",loss)
                loss.backward()
                check("gradients",torch.cat([p.grad.flatten() for p in params]))
                opt.step()
                check("parameters",torch.nn.utils.parameters_to_vector(params))
assert next(lines,None) is None
for key in errors:
    print(key, counts[key], "max absolute error", errors[key])
print("PASS",sum(counts.values()),"scalar comparisons")
