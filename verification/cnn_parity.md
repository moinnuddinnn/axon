# Native CNN parity with PyTorch

Run from the AXON root on Linux with GCC and Python 3.11–3.14. The probe
builds against the checkout in a temporary directory. No installed AXON
extension is loaded. PyTorch is only a verification dependency.

```sh
python -m venv ~/.venvs/axon-parity
~/.venvs/axon-parity/bin/python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
~/.venvs/axon-parity/bin/python verification/cnn_parity.py
```

Seed 42 generates fresh float64 values for each configuration. Each batch is
2 × 2 × 6 × 10 with three 2 × 3 kernels spanning both channels. The grid
varies each convolution stride (1 or 2), each padding (0 or 1), bias,
pool type and 2 × 2 pool stride (1 or 2). Both engines consume identical
inputs, weights, biases and upstream gradients. Checks use absolute tolerance
1e-11 plus relative tolerance 1e-10 times the absolute reference value.

## Reference run

Linux x86-64, Python 3.12, CPU, one PyTorch thread. Maximum absolute
errors can vary with platform and floating-point evaluation order.

```text
PyTorch 2.16.0+cpu CPU float64
conv           24624 max_abs=3.553e-15
max             5388 max_abs=3.553e-15
pool_dx        24624 max_abs=0.000e+00
input_dx       30720 max_abs=3.553e-15
kernel_dw       4608 max_abs=1.421e-14
bias_db          192 max_abs=5.329e-15
average         5388 max_abs=1.776e-15
95544 values passed across 128 configurations
```

This covers native convolution and pooling, including backpropagation from
the pooled output. It does not verify dense layers, the Python model wrapper,
optimizers, training accuracy or behavior at tied maxima. The native pooling
suite checks tie handling separately.
