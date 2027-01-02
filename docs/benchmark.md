# CPU digits comparison

From a checkout with AXON, NumPy, scikit-learn and optionally CPU PyTorch
installed, run `python benchmarks/compare.py`. The scikit-learn digits data
ships with that package. No network download is needed by the script.

The benchmark uses a fixed stratified 80/20 split, training-only standardization,
float64, 64–32–10 tanh networks, Adam at 0.003, mini-batches of 64 and ten epochs.
One warmup precedes seeds 41–43. Report median elapsed training time and
mean test accuracy. Imports, external preprocessing and prediction are excluded.
Setup costs inside fit differ, as do initial weights, shuffles and optimizer
implementations. This is a small end-to-end training comparison, not a kernel
benchmark or a general speed ranking. Single-thread settings are requested.

| Implementation | Median ms | Accuracy |
|---|---:|---:|
| AXON 0.9 | 57.44 | 96.94% |
| NumPy 2.3.5 reference | 32.49 | 96.30% |
| scikit-learn 1.8.0 | 88.43 | 97.04% |
| PyTorch 2.16.0+cpu | 250.62 | 96.48% |

Measured locally on Linux x86-64 with CPython 3.12. AXON used the same
native engine as 0.8. Repeat on your deployment hardware.

## Conv2D forward on CPU

Run `python benchmarks/conv_simd.py` from a checkout with GCC. Use
`--check` for parity only or `--sanitize` for Linux ASan and UBSan checks.
The driver builds two versions in a temporary directory, disables floating
point contraction for byte comparisons and checks both outputs and dispatch
coverage. Timings are median CPU milliseconds per forward call across seven
groups of ten calls after warmup, alternating order. All timed kernels use
3×3 filters with padding one and bias. Shapes are NCHW.

On GCC/Clang x86-64 builds, CPUs with AVX2 compute four interior columns
at once for horizontal strides one and two. Remaining columns, unsupported
CPUs and AXON_SCALAR builds use the scalar path. Backpropagation is unchanged.
A zero SIMD count means the timing compares two scalar paths. These measurements
exclude Python overhead and do not estimate training speed.

## CPU threads for forward convolution

Linux and macOS extension builds support opt-in POSIX threads. For example,
run `AXON_NUM_THREADS=4 python benchmarks/cnn_mnist.py`. Set the variable
before starting Python. The default is one thread. Values outside 1–32 or
non-decimal values select one thread. Other platforms retain serial execution.
Standalone C builds can enable this with `-DAXON_PTHREADS -pthread`.

The limit includes the caller. Each participant needs at least one output
plane and 1,048,576 nominal multiply-adds on average. Workers are created per
call. If a launch fails the caller computes the remaining planes. Backward
convolution stays serial. When running multiple processes, start with one
thread each to avoid oversubscription.

On Linux or macOS run `python benchmarks/conv_threads.py` to compare limits
1, 2 and 4 on a 5×8×31×33 input and 13 filters of size 3×3. The benchmark
reports median wall time per call across seven groups of ten after warmup,
including worker creation and joining. Small workloads may stay serial.

## Full MNIST classification

Install this checkout with `python -m pip install .` and run
`AXON_NUM_THREADS=4 python benchmarks/cnn_full_mnist.py --save mnist.axon`.
Omit `--save` to skip the checkpoint. The existing `cnn_mnist.py` remains
a small smoke test. Its results use different examples and training settings.

The full experiment verifies SHA-256 digests before decoding cached IDX files
in `~/.cache/axon/mnist`. It normalizes bytes to [0, 1] and builds nested
image lists on demand. Each epoch shuffles 60,000 training samples with the
model RNG (seed 42). The model uses 16 stride-two 5×5 ReLU filters, 2×2 max
pooling, a 64-unit ReLU layer and a 10-way softmax. Adam uses 0.002 for four
epochs and 0.0005 thereafter. Defaults are six epochs and batch size 128.
The final partial batch is included. Epoch losses are sample-weighted
pre-update means. The script reports top-1 accuracy on all 10,000 official
test images after training. Keep the test split out of hyperparameter tuning.
Use `--epochs` and `--batch` to override the defaults and report any changes.

## CIFAR-10 RGB baseline

Install the checkout with `python -m pip install .`, then run
`AXON_NUM_THREADS=4 python benchmarks/cnn_cifar10.py --save cifar10.axon`.
Omit `--save` to skip writing a checkpoint. The first run downloads the
[official binary archive](https://www.cs.toronto.edu/~kriz/cifar.html)
(170 MB) into `~/.cache/axon/cifar10`. Each run checks its SHA-256 digest.
The loader reads six named files in memory without unpacking files to disk.
It preserves planar RGB order and maps channel bytes to [-1, 1] on demand.

This CPU baseline uses seed 42, 16 stride-two 3×3 filters with padding one,
ReLU, 2×2 max pooling, a 64-unit ReLU layer and ten softmax outputs.
It trains with Adam at 0.002 on all 50,000 training images for three epochs
with batches of 128, including the partial batch. Use `--epochs` and
`--batch` to override these settings. There is no data augmentation.
Reported loss is the sample-weighted pre-update mean. Top-1 accuracy uses
the separate 10,000-image test batch only after training. Use a validation
split from training data for any tuning.

## RGB numerical parity

In a separate verification environment with this checkout installed and
CPU PyTorch 2.16.0, run `python verification/cnn_threads.py`. PyTorch is
only needed for verification. The reference runs single-threaded in float64.
The AXON checks request 1, 2 and 4 threads on 32×32 RGB batches of 11
(stride one) and 41 (stride two). Both shapes exceed the four-thread work
threshold. Compare convolution with ReLU and gradients for inputs, weights
and biases. The gradients use AXON's serial backward pass.

A second check compares three AdamW updates with batch normalization at
thread limits 1 and 4. It checks loss, parameters, running means and variances,
and inference probabilities after each update. Both AXON models reload from
disk before update three while the reference continues uninterrupted.

AXON results must agree exactly across the tested thread limits. Against
PyTorch each value must satisfy absolute error ≤ 1e-11 + 1e-9 × |reference|.
Counts include repeated comparisons across thread limits. The parity script
tests numerical behavior. On Linux, `python benchmarks/conv_threads.py --sanitize`
separately checks native worker launches and simulated launch failure.

## AXON and PyTorch CPU comparison

On Linux, install the checkout and CPU PyTorch 2.16.0 in the same environment.
Run `python benchmarks/cpu_compare.py --out /tmp/cpu.csv`. No dataset download
is required. The recorded run is in [cpu.csv](../verification/cpu.csv).

Both engines use float64, the CIFAR-10 architecture above, identical initial
parameters, synthetic RGB inputs (seed 42) and plain SGD at 0.01. The script
checks all ten probabilities on one image before training, after one step and
after the last step, plus the first loss, against single-thread AXON. The
comparison uses absolute tolerance 1e-11 and relative tolerance 1e-9.

Each engine and thread limit runs in a fresh process. Inputs are prepared in
the public API's native format (nested lists for AXON and tensors for PyTorch).
AXON's internal input conversion is timed. Both return Python probabilities.
After two warmups per operation, report median wall time over nine trials of
20 single-image calls and throughput from the median of nine batch-64 updates.
Peak RSS is Linux VmHWM for the whole worker, including imports, data setup,
inference and training. It is not model size. Thread limits apply to AXON's
forward convolution and PyTorch's intra-op pool respectively. AXON keeps
single-image inference serial for this shape.

| Engine | Thread limit | Inference ms | Training images/s | Peak MiB |
|---|---:|---:|---:|---:|
| AXON | 1 | 0.672 | 670.2 | 81.3 |
| AXON | 2 | 0.574 | 584.4 | 81.2 |
| AXON | 4 | 0.470 | 558.0 | 81.0 |
| PyTorch | 1 | 0.143 | 5227.3 | 247.9 |
| PyTorch | 2 | 0.169 | 11544.1 | 248.6 |
| PyTorch | 4 | 2.594 | 1698.4 | 249.0 |

One shared AMD EPYC 9V74 host, Python 3.12.16, AXON 1.3.0.dev0.
The four-thread PyTorch slowdown and variation between serial AXON inference
runs warrant repeating on dedicated hardware. CI checks parity and completion
only. These timings are not performance thresholds.

## CNN input conversion

Run `AXON_NUM_THREADS=1 python benchmarks/cnn_input.py` after installing the
checkout. This compares the 1.3.0 recursive converter and the current converter
on the same native build with 64 synthetic RGB images. It checks the flattened
data, 11 paired SGD losses and final predictions for exact equality. The
first two updates warm up both models. The remaining nine alternate execution
order. Reported medians cover input conversion alone and the entire training
step including conversion. A faster conversion affects only part of the step.
