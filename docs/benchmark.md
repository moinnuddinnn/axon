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
