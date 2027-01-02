# AXON verification report

[Native CNN parity with PyTorch](cnn_parity.md) · [Run the comparison](cnn_parity.py)

[Run in Colab](https://colab.research.google.com/github/moinnuddinnn/axon/blob/main/notebooks/verification.ipynb) · [Iris measurements](results/iris.csv) · [Digits measurements](results/digits.csv)

![Measurements from the CPU run](results/overview.png)

## Numerical agreement

Tested the 1.0.0rc1 engine at 843d9e6 on Linux x86-64, CPython 3.12,
PyTorch 2.16.0+cpu, NumPy 2.3.5 and scikit-learn 1.8.0. The C probe uses
internal functions in a separate test executable. PyTorch receives AXON's
initial weights and biases in float64. A fixed three-row batch passes through
two hidden layers (9 and 5 units) for three consecutive optimizer steps.
The 63 configurations cross three tasks, three activations and seven optimizers.
All 44,037 scalar checks passed at absolute and relative tolerances of 1e-10.

| Quantity | Values | Largest absolute difference |
|---|---:|---:|
| First hidden layer | 5,103 | 5.56e-16 |
| Second hidden layer | 2,835 | 5.00e-16 |
| Logits | 1,134 | 5.56e-16 |
| Predictions | 1,134 | 4.45e-16 |
| Mean loss | 189 | 6.67e-16 |
| Parameter gradients | 16,821 | 4.45e-16 |
| Updated parameters | 16,821 | 7.08e-16 |

Errors rounded upward. This checks the tested dense paths. Cross-framework
comparisons exclude dropout, clipping, scheduling and checkpoint loading.
The separate finite-difference suite uses fixed dropout masks.

## Predictive results

Iris, 50 paired seeds, 64 and 32 tanh units, 200 epochs. Mean held-out
accuracy was 95.40% for AXON (sample SD 3.74 percentage points) and 95.33%
for scikit-learn. Test sets overlap. Both scored 28/30 at seed 42. AXON's
metrics matched scikit-learn on AXON predictions for all seeds. Median times
were 114.74 and 247.29 ms respectively. AXON includes split creation and
preprocessing. Scikit-learn reuses those indices and fits its own scaler.
Sine interpolation on [-π,π] gave held-out RMSE 0.006919 and R² 0.999912.

| Digits implementation | Median training ms | Mean accuracy |
|---|---:|---:|
| AXON | 43.06 | 96.94% |
| NumPy | 44.70 | 96.30% |
| scikit-learn | 82.32 | 97.04% |
| PyTorch | 122.78 | 96.48% |

Three timed seeds per implementation after one warmup. See [protocol and earlier run](../docs/benchmark.md).
Timing varies by machine and run. Implementations have different setup costs,
initializations and shuffles. These comparisons do not establish a general ranking.

## Reproduce locally

Use a fresh Linux environment with GCC. From the repository root run the
following. The scripts replace the result CSVs and chart in this checkout.

```sh
python -m pip install . torch scikit-learn numpy matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 MPLBACKEND=Agg
python verification/parity.py
python benchmarks/compare.py verification/results/digits.csv
python verification/experiments.py
```
