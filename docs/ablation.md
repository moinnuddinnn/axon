# Block 12 — Full MNIST and Fashion-MNIST replay ablations

## Run on Linux

Install AXON from the checkout. NumPy is an extra dependency for this
benchmark only. The runner uses Unix fork and process resource accounting.
It caches the original gzip files from the Google CVDF MNIST mirror and
the TensorFlow Keras Fashion-MNIST mirror under ~/.cache/axon/{mnist,fashion}.
It verifies SHA-256 before decompression. Use --data for a different cache
parent. A complete run creates a new CSV and leaves earlier files untouched.

```sh
python -m pip install -e .
python -m pip install numpy
python -m unittest test_axon
python -m unittest discover -s benchmarks
python benchmarks/report_ablation.py verification/ablation.csv
out=$(mktemp -d)/ablation.csv
python benchmarks/ablation.py --workers 2 --out "$out" &&
python benchmarks/report_ablation.py "$out"
```

## Protocol

Each dataset uses all 60,000 training and 10,000 official test images at
28×28, scaled by 255. The trainable 784–16–10 tanh model sees each training
image once in the incoming stream. Adam uses .003. Each batch contains up to
128 new rows plus 16 old rows after task one. Sequential skips replay.
The last batch of each task may be smaller. Replayed examples are additional
exposures. The 80-example budget counts eligible old examples, not the
dataset resident in memory. Each task boundary rebuilds a class-balanced
pool from fixed random per-class prefixes of the training set.

Six paired seeds rotate three orders twice per dataset. The five tasks are
01/23/45/67/89, 89/67/45/23/01 and 45/01/89/23/67. Each method receives
the same initialization, streams and eligible pools within each seed.
Because seeds and orders vary together, their effects cannot be separated.
This is a different protocol from Block 11, including network width, task
exposure and replay fraction. Compare methods within the new experiment.

- Random and balanced draw from all 80 records without replacement.
- Similarity takes the top 16 by cosine to the incoming mean embedding.
- Conflict takes the 16 most opposed output gradients among the closest 32.
- Hybrid32 uses the [Block 11 scoring rule](hybrid.md) with 32 candidates.
  Hybrid80 changes only the shortlist size. All keys are recomputed locally
  before selection. No Ket server is involved.
- The three leave-one-out methods remove conflict, distance or class coverage
  from hybrid32. With conflict disabled ties follow similarity order.

The vectorized benchmark computes the output gradient for softmax cross
entropy from prediction errors and the final hidden activations augmented
with a constant for bias. A test compares the selected IDs at both shortlist
sizes with AXON's native gradient path on three fixtures. Training and
prediction still use AXON. The benchmark does not change the public API.

## Reading the results

[Raw results](../verification/ablation.csv) contain 120 runs. Columns sXtY
measure accuracy on task Y after stage X, with all ten outputs eligible.
Final accuracy weights the five task accuracies equally. Incoming averages
immediate accuracy for tasks two through five. Forgetting averages each
earlier task's best pre-final accuracy minus its final score. Values are
in percentage points. The report recalculates these from all 1,800 cells,
checks pairing, and reports sample SD and within-seed changes versus hybrid32.
These are descriptive comparisons on reused test sets.

Selection and update times are mean wall milliseconds per step after task
one, summarized by the median across runs. They include Python and NumPy
overhead, including lazy imports, and exclude evaluation and pool setup.
Peak MiB is median per-worker peak RSS, including shared image pages.
Workers run concurrently, so timings depend on load. The archived run
used six workers. RSS is neither exclusive replay storage nor additive
across workers. Use one worker for timing comparisons on your hardware.

## Results

Mean final accuracy (%) ± sample SD, six seeds per dataset.

| Method | MNIST | Fashion-MNIST |
|---|---:|---:|
| Sequential | 18.14 ± 3.91 | 18.55 ± 4.39 |
| Random | 26.67 ± 5.54 | 26.94 ± 7.78 |
| Balanced | 28.71 ± 3.82 | 25.68 ± 7.38 |
| Similarity | 18.26 ± 3.93 | 19.95 ± 4.56 |
| Conflict | 18.43 ± 3.54 | 20.08 ± 5.97 |
| Without conflict | 20.22 ± 3.64 | 20.04 ± 0.90 |
| Without distance | 19.50 ± 2.02 | 20.97 ± 2.98 |
| Without coverage | 18.53 ± 4.06 | 19.72 ± 5.87 |
| Hybrid32 | 18.43 ± 3.98 | 21.57 ± 3.22 |
| Hybrid80 | 26.34 ± 7.28 | 23.52 ± 5.30 |

Expanding the shortlist gained 7.91 ± 6.13 points on MNIST and 1.96 ± 2.94
on Fashion-MNIST (paired changes). Removing each term separately increased
mean accuracy on MNIST and decreased it on Fashion-MNIST. No individual
term has a consistent advantage here. Hybrid80 also took about 8 ms
per selection versus under 0.1 ms for balanced or random draws.

Even the highest-accuracy policies lost over 80 points from earlier tasks'
peaks. The models learned each incoming pair well but retained little.
A useful follow-up is to vary the ratio of replay to incoming examples
while keeping the full candidate pool, network and update count fixed.
