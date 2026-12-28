# AXON

A CPU library for fully connected networks in C and Python. Uses the CPython API and system math library. No third-party Python runtime dependencies.

## Build from source

With CPython, matching development headers and a C compiler, run `python -m pip install .` in a virtual environment.

```python
import axon
X, y = [[0,0], [0,1], [1,0], [1,1]], [0,1,1,0]
net = axon.ANN([2, 8, 1], task="binary")
net.train(X, y, epochs=1000, lr=0.05)
print(net.predict(X))
```

Widths include input and output. Choose binary (one output), multiclass (at least two), or regression. Auto infers from labels on first training and can misinterpret soft labels. Hidden activations include tanh, relu and sigmoid. Classification predictions are probabilities. Training returns average loss during the last epoch, before each batch update.

Use `net.save("model.bin")` and `axon.load("model.bin")` for same-platform inference. Adam resets on every train call. The original ann import remains available.

## Verification

Run `python -m unittest -v test_axon` and `python test.py`. The latter creates m.bin in the working directory and measures training fit only.

## Development priorities

Separate the C engine from CPython, check gradients numerically, compute classification losses from logits, persist optimizer state, then benchmark batch operations. The current prototype uses double precision and sample-wise forward passes.
