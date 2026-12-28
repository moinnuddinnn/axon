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

Check gradients numerically, persist optimizer state, then benchmark batch operations. The current prototype uses double precision and batched training.

## Standalone C17 engine (0.4.0)

Run `gcc -std=c17 -Wall -Wextra -Werror axon_core.c matrix.c test_native.c -lm -o /tmp/axon-test && /tmp/axon-test`.
See test_native.c for the complete training lifecycle. Supply dense arrays of doubles in row-major order, including one-hot rows for multiclass targets. Keep the network alive during training and release it with axon_free. Prediction requires a resolved task and a scratch array large enough for all layers. The returned output points into that scratch array.

Classification uses logits for stable loss evaluation. A numerical error aborts the current batch before its weights are applied. Earlier batches remain applied. The Python extension handles input conversion, checkpoint I/O and interrupt polling.

### Matrix operations

Training packs shuffled samples into contiguous layer blocks. For each batch the engine computes X Wᵀ + b, sums bias gradients by column and evaluates Δᵀ X and Δ W using strided matrix views. Transposition swaps strides without copying. The final batch uses its actual row count. Scratch memory for activations and deltas takes 16 × min(batch, rows) × sum(layer widths) bytes. Reduce batch size when memory is limited.

Run `gcc -std=c17 matrix.c test_matrix.c -o /tmp/axon-matrix && /tmp/axon-matrix` for the matrix checks. These are scalar C kernels with no external BLAS dependency.
