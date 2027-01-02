"""Compare native Conv2D -> pooling with PyTorch CPU float64 autograd."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(42)
    root = Path(__file__).resolve().parents[1]
    inputs, expected = [], []
    cases = 0
    for sh, sw, ph, pw, step, avg, bias in product(
            (1, 2), (1, 2), (0, 1), (0, 1), (1, 2), (0, 1), (0, 1)):
        config = (sh, sw, ph, pw, step, avg, bias)
        inputs.append(" ".join(map(str, config)))

        def sample(*shape):
            v = torch.randn(shape, generator=rng, dtype=torch.float64)
            inputs.append(" ".join(map(str, v.flatten().tolist())))
            return v.requires_grad_()

        x, w, b = sample(2, 2, 6, 10), sample(3, 2, 2, 3), sample(3)
        z = F.conv2d(x, w, b if bias else None, (sh, sw), (ph, pw))
        z.retain_grad()
        y = (F.avg_pool2d if avg else F.max_pool2d)(z, 2, step)
        y.backward(sample(*y.shape).detach())
        for name, v in (("conv", z), ("average" if avg else "max", y),
                        ("pool_dx", z.grad), ("input_dx", x.grad),
                        ("kernel_dw", w.grad), ("bias_db", b.grad)):
            if v is not None:
                expected.append((config, name, v.detach().flatten()))
        cases += 1

    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "cnn_probe"
        subprocess.run(["gcc", "-std=c17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I.", "verification/cnn_probe.c", "tensor.c", "conv2d.c",
                        "pool2d.c", "-lm", "-o", exe], cwd=root, check=True)
        output = subprocess.check_output([exe], text=True, input="\n".join(inputs)+"\n")

    counts, errors = defaultdict(int), defaultdict(float)
    for line, (config, name, ref) in zip(output.splitlines(), expected, strict=True):
        actual = torch.tensor(list(map(float, line.split())), dtype=torch.float64)
        torch.testing.assert_close(actual, ref, rtol=1e-10, atol=1e-11,
                                   msg=lambda msg: f"{config} {name}: {msg}")
        counts[name] += ref.numel()
        errors[name] = max(errors[name], (actual-ref).abs().max().item())
    print(f"PyTorch {torch.__version__} CPU float64")
    for name in counts:
        print(f"{name:12} {counts[name]:7} max_abs={errors[name]:.3e}")
    print(f"{sum(counts.values())} values passed across {cases} configurations")


if __name__ == "__main__":
    main()
