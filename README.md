# AXON

**AXON 1.3.0** · [Continual learning report](https://github.com/moinnuddinnn/axon/blob/v1.3.0/docs/research.md) · [Replay API](https://github.com/moinnuddinnn/axon/blob/v1.3.0/docs/API.md#persistent-replay-with-ket) · [Headless example](https://github.com/moinnuddinnn/axon/blob/v1.3.0/examples/replay.py)

[![PyPI](https://img.shields.io/pypi/v/axon-nn.svg)](https://pypi.org/project/axon-nn/)
[![Native tests](https://github.com/moinnuddinnn/axon/actions/workflows/tests.yml/badge.svg)](https://github.com/moinnuddinnn/axon/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/moinnuddinnn/axon/blob/main/LICENSE)

Train dense and convolutional networks on the CPU. AXON pairs a Python API
with native C17 kernels for forward passes and backpropagation.
It takes Python lists or CSV files and requires no third-party Python packages at runtime.

[API guide](https://github.com/moinnuddinnn/axon/blob/main/docs/API.md) · [Examples](https://github.com/moinnuddinnn/axon/tree/main/examples) · [Verification in Colab](https://colab.research.google.com/github/moinnuddinnn/axon/blob/main/notebooks/verification.ipynb) · [Benchmarks](https://github.com/moinnuddinnn/axon/blob/main/docs/benchmark.md) · [Releases](https://github.com/moinnuddinnn/axon/releases)

## Install

```sh
python -m pip install axon-nn
```

Install **`axon-nn`** and import **`axon`**. Use a fresh virtual environment
to avoid conflicts with other packages named `axon` or `ann`.
The release workflow targets wheels for CPython 3.11–3.14 on Linux x86-64,
Windows x86-64 and macOS Apple silicon.

## Convolutional networks

```python
import axon

model = axon.Sequential([
    axon.Conv2D(1, 6, 3, stride=2, activation="relu"),
    axon.MaxPool2D(2), axon.Flatten(), axon.Dense(10, activation="softmax")
])
# images: [batch, channels, height, width], labels: integer class IDs
# model.train(images, labels, epochs=5, batch=32, lr=0.001, optimizer="adam")
# model.save("digits.axon")
# restored = axon.load("digits.axon")
```

Run `python examples/cnn.py` for inference or `python benchmarks/cnn_mnist.py`
to train on a balanced MNIST subset. CNN training supports SGD, Adam and AdamW
with BatchNorm2D and Dropout2D. Ket is optional for replay.

[CNN API](https://github.com/moinnuddinnn/axon/blob/v1.3.0/docs/API.md#cnn-inference-and-training) · [PyTorch checks](https://github.com/moinnuddinnn/axon/blob/v1.3.0/verification/cnn_parity.md) · [Replay experiment](https://github.com/moinnuddinnn/axon/blob/v1.3.0/docs/cnn_replay.md)

### CPU results

| Dataset | Training / test images | Epochs | Top-1 test accuracy |
|---|---:|---:|---:|
| MNIST | 60,000 / 10,000 | 6 | 98.58% |
| CIFAR-10 | 50,000 / 10,000 | 3 | 59.55% |

These are single runs with seed 42. From an installed source checkout, run
`python benchmarks/cnn_full_mnist.py` or `python benchmarks/cnn_cifar10.py`.
The [benchmark guide](https://github.com/moinnuddinnn/axon/blob/v1.3.0/docs/benchmark.md)
covers dataset checksums, architectures and a CPU comparison with PyTorch.
AXON used less peak process memory and trained more slowly on that RGB workload.

Compatible x86-64 GCC and Clang builds select AVX2 automatically. Linux and
macOS users can set `AXON_NUM_THREADS=4` before starting Python to try
parallel forward convolution. The default is one thread. Backward convolution
remains serial. Measure your workload before increasing the thread limit.

## Learn XOR in five lines

XOR returns 1 when the inputs differ. Run this example immediately after installation.

```python
import axon
X, y = [[0,0], [0,1], [1,0], [1,1]], [0,1,1,0]
net = axon.ANN([2, 8, 1], task="binary")
net.train(X, y, epochs=1000, lr=0.05)
print([int(p >= 0.5) for p in net.predict(X)])  # [0, 1, 1, 0]
```

The network has two inputs, eight hidden units and one output. The last
line converts probabilities to labels. This example checks that the network
can fit four training points. For a held-out evaluation, try the CSV example below.

| Start with | Use it for |
| --- | --- |
| `Classifier` or `Regressor` | Split tabular data, fit preprocessing on training rows and evaluate predictions |
| `Sequential` | Build dense networks or NCHW convolutional classifiers |
| `ANN` | Specify layer widths and train directly on arrays of values |

## Try the two rings project

Can a network tell which ring a point belongs to using only its x and y coordinates?
The [example](https://github.com/moinnuddinnn/axon/blob/main/examples/rings.py)
generates 600 noisy points and learns a curved decision boundary.
It uses early stopping introduced in AXON 1.1. In a fresh environment, run from the repository root:

```sh
python -m pip install .
python examples/rings.py
```

Open `rings.svg` in your browser. In the sample run, AXON restored epoch 50
after 65 epochs and classified 116 of 120 test points correctly. Try changing
the noise level or hidden widths and compare validation loss before testing.

![Two rings with test predictions](https://raw.githubusercontent.com/moinnuddinnn/axon/main/examples/rings.svg)

## Classify CSV rows in five lines

From a checkout of the [repository](https://github.com/moinnuddinnn/axon), use the included [sample CSV](https://github.com/moinnuddinnn/axon/blob/main/examples/points.csv) or substitute your own file and target column.

```python
import axon as ax
data = ax.Dataset.from_csv("examples/points.csv", target="group")
model = ax.Classifier([16, 8])
model.fit(data, epochs=100)
print(model.evaluate())
```

Use Regressor for a single numeric target. Supply numeric feature columns in
the same order at prediction time. CSV class labels stay strings. Classifier
predict returns labels and predict_proba returns probabilities in classes_ order.
The standard-library data layer accepts Dataset(X, y) too. Training runs in C.

Dataset defaults to test_size=.2, validation_size=.1, seed=42. Classification
splits by class, preserving training examples. Counts round per group and
tiny datasets can have empty splits. evaluate() uses test rows, and
evaluate("validation") uses validation rows. Empty splits raise ValueError.
These random splits assume independent rows. Each fit creates a fresh model.

Missing feature markers (blank, NA, NaN, ?) use the training mean, or set
missing="error". Select scale="standard", "minmax" or None. All statistics
use training rows only. Entirely missing training columns raise ValueError.
Classification precision, recall and F1 are macro averages with undefined
terms scored zero. Confusion matrix rows are actual labels and columns are
predictions. Regression reports MSE, MAE, RMSE and R² (None for constant
targets). Use model.save("model.axon") and ax.load("model.axon") to preserve the fitted transform and labels. See [API](https://github.com/moinnuddinnn/axon/blob/main/docs/API.md) and [benchmarks](https://github.com/moinnuddinnn/axon/blob/main/docs/benchmark.md).

## Native network interface

Use `net.predict(X)` for probabilities before thresholding in the XOR example. Widths include input and output. Choose binary (one output), multiclass (at least two), or regression. Auto infers from labels on first training and can misinterpret soft labels. Hidden activations include tanh, relu and sigmoid. Classification predictions are probabilities. Training returns average loss during the last epoch, before each batch update.

Use `net.save("model.bin")` and `axon.load("model.bin")` for same-platform inference. Optimizer state persists across training calls. The original ann import remains available.

## Verification

The [numerical verification report](https://github.com/moinnuddinnn/axon/blob/main/verification/README.md) compares the
1.0.0 release candidate with PyTorch using identical initial parameters.
All 44,037 scalar comparisons passed across 63 configurations, including
checks of gradients and parameter updates. The report describes which paths were tested.

## Build from source on Linux or macOS

Install a C17 compiler and CPython development headers first.

```sh
git clone https://github.com/moinnuddinnn/axon.git
cd axon
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

Run `python -m unittest -v test_axon` and `python test.py`. The integration examples measure training fit only. Run python -I test_installed.py to check the installed package.

## Development priorities

Extend benchmark coverage to more machines and workloads. AXON uses double precision and batched training.

## Standalone C17 engine

Run `gcc -std=c17 -Wall -Wextra -Werror axon_core.c matrix.c optimizer.c test_native.c -lm -o /tmp/axon-test && /tmp/axon-test`.
See test_native.c for the complete training lifecycle. Supply dense arrays of doubles in row-major order, including one-hot rows for multiclass targets. Keep the network alive during training and release it with axon_free. Prediction requires a resolved task and a scratch array large enough for all layers. The returned output points into that scratch array.

Classification uses logits for stable loss evaluation. A numerical error aborts the current batch before its weights are applied. Earlier batches remain applied. The Python extension handles input conversion, checkpoint I/O and interrupt polling.

### Matrix operations

Training packs shuffled samples into contiguous layer blocks. For each batch the engine computes X Wᵀ + b, sums bias gradients by column and evaluates Δᵀ X and Δ W using strided matrix views. Transposition swaps strides without copying. The final batch uses its actual row count. Scratch memory for activations and deltas takes min(batch, rows) × 16 × sum(layer widths) bytes. Reduce batch size when memory is limited.

Run `gcc -std=c17 matrix.c test_matrix.c -o /tmp/axon-matrix && /tmp/axon-matrix` for the matrix checks. Contiguous right operands with at least eight columns can use runtime-dispatched AVX2 on x86-64 GCC or Clang. Other paths use portable C. No external BLAS is required.

## Sequential models

```python
import axon as ax
model = ax.Sequential([
    ax.Dense(4, 64, activation="relu", init="he_uniform"),
    ax.Dropout(0.2),
    ax.Dense(64, 32, activation="tanh"),
    ax.Dense(32, 3, activation="softmax")
], seed=42, loss="cross_entropy")
```

Sequential returns a native ANN. Use its existing train, predict and save methods.
Hidden activations are relu, tanh and sigmoid. Dropout randomly drops hidden
activations during training and scales survivors by 1/(1-rate). Prediction
uses all units. Automatic initialization uses He uniform for ReLU and Xavier
uniform otherwise. Both can be chosen explicitly with he_uniform or xavier_uniform.

The output selects the loss automatically. A linear output uses mse, a single
sigmoid uses binary_cross_entropy and softmax uses cross_entropy. An explicit
loss validates this pairing. ANN3 checkpoints preserve hidden activations
and dropout rates. This version reads ANN1 and ANN2 files. Earlier versions cannot read
ANN3. Legacy files restore weights with fresh optimizer state.

## Stateful optimization

```python
net.train(X, y, epochs=10, optimizer="adamw", lr=.002, batch=16,
          weight_decay=.01, clip_norm=1.0, decay=.001)
net.save("resume.bin")
net = axon.load("resume.bin")
net.train(X, y, epochs=5)
```

Choose adam (default), adamw, sgd, momentum, nesterov, adagrad or rmsprop.
Momentum uses 0.9, RMSProp uses 0.99 and Adam variants use 0.9/0.999.
AdamW applies decoupled weight decay to all parameters including biases
(default 0.01). Only AdamW accepts nonzero weight_decay. clip_norm limits
the global L2 norm of the batch-mean gradient. The learning rate at update
t is lr / (1 + decay * t), starting at t=0. Both controls default to zero
(disabled). Each optimizer reserves two doubles per parameter for state.

Omitted settings persist except epochs and verbose. Changing optimizer or
passing reset=True clears moments and the schedule counter, preserving weights
and random state. ANN3 saves these settings, moments, step and RNG. Resume
at completed epoch boundaries on the same platform with identical data order.
Mid-epoch progress is not saved. Shuffling now starts from identity each epoch,
so trajectories can differ from 0.5.0.

## Performance and gradient checks

```sh
gcc -std=c17 -O3 benchmark.c matrix.c optimizer.c axon_core.c -lm -o /tmp/bench
/tmp/bench
gcc -std=c17 -O3 test_gradients.c matrix.c optimizer.c axon_core.c -lm -o /tmp/grad
/tmp/grad
```

For the baseline, copy benchmark.c to a checkout of 0f528f8 and build with
the same flags. Five alternating pairs on one Linux x86-64 AVX2 host, GCC
14.2.0, median process CPU milliseconds. Results depend on CPU and workload.

| Workload | 0.7.0 | 0.8.0 |
|---|---:|---:|
| 128×128 AB, per product over 80 repetitions | 2.4719 | 0.5108 |
| 128×128 ABᵀ, same repetitions | 2.1223 | 0.6693 |
| 128-128-128 regression, 128 samples, batch 32, 12 epochs | 155.826 | 72.792 |

The training example uses 192 KiB for activations and deltas versus 256 KiB
previously. This is calculated buffer capacity, excluding parameters, gradients,
optimizer state and other allocations. Hidden slopes share the delta buffer.
The gradient test compares full-batch SGD against central differences with
a fixed dropout mask. Add -DAXON_SCALAR to disable explicit AVX2 dispatch.

## Project links

[Changelog](https://github.com/moinnuddinnn/axon/blob/main/CHANGELOG.md) · [Contributing](https://github.com/moinnuddinnn/axon/blob/main/CONTRIBUTING.md) · [Security](https://github.com/moinnuddinnn/axon/blob/main/SECURITY.md) · [MIT license](https://github.com/moinnuddinnn/axon/blob/main/LICENSE)

## Continual learning experiment

See the [four-strategy forgetting benchmark](docs/forgetting.md) for the protocol, per-seed results and reproduction commands.

[Split MNIST subset](docs/split_mnist.md) compares four strategies across five digit pairs and two replay budgets.

[Trainable encoder comparison](docs/encoder.md) tests refreshed replay keys against the frozen Split MNIST controls.

[Replay memory experiment](docs/retention.md) compares reservoir retention and class-balanced replay batches.

[Hybrid replay](docs/hybrid.md) combines gradient conflict, embedding diversity and class coverage.

[Full MNIST and Fashion-MNIST ablations](docs/ablation.md) compare ten replay policies using every original image.

[Replay scaling](docs/scaling.md) measures how replay ratio and exemplar capacity affect retention on both full datasets.
