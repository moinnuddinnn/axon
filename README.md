# AXON

Train fully connected neural networks on a CPU with a C17 engine and a
Python interface. AXON accepts lists or CSV data and has no required
third-party Python runtime packages.

[Run verification in Colab](https://colab.research.google.com/github/moinnuddinnn/axon/blob/main/notebooks/verification.ipynb) · [Numerical verification and results](verification/README.md)

**1.0.0 release preparation · MIT · Source installation**

[API](docs/API.md) · [Benchmarks](docs/benchmark.md) · [Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Install on Linux or macOS

Use CPython 3.11–3.14 with development headers and a C17 compiler.
Use a fresh environment because other distributions may share the
`axon` and `ann` import names. The distribution name is `axon-nn`.

```sh
git clone https://github.com/moinnuddinnn/axon.git
cd axon
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Five-line CSV example

After installing from source, run this from the repository root with the included synthetic data.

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
targets). Use model.save("model.axon") and ax.load("model.axon") to preserve the fitted transform and labels. See [API](docs/API.md) and [benchmarks](docs/benchmark.md).

## Native network interface

Use this lower-level API to specify all widths explicitly and resume training.

```python
import axon
X, y = [[0,0], [0,1], [1,0], [1,1]], [0,1,1,0]
net = axon.ANN([2, 8, 1], task="binary")
net.train(X, y, epochs=1000, lr=0.05)
print(net.predict(X))
```

Widths include input and output. Choose binary (one output), multiclass (at least two), or regression. Auto infers from labels on first training and can misinterpret soft labels. Hidden activations include tanh, relu and sigmoid. Classification predictions are probabilities. Training returns average loss during the last epoch, before each batch update.

Use `net.save("model.bin")` and `axon.load("model.bin")` for same-platform inference. Optimizer state persists across training calls. The original ann import remains available.

## Verification

Run `python -m unittest -v test_axon` and `python test.py`. The integration examples measure training fit only. Run python -I test_installed.py to check the installed package.

## Development priorities

Extend benchmark coverage to more machines and workloads. The current prototype uses double precision and batched training.

## Standalone C17 engine (0.8.0)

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

## Stateful optimization (0.6.0)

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

## Performance and gradient checks (0.8.0)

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
