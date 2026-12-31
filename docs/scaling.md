# Block 12.5 — Replay ratio and memory capacity

## Reproduce on Linux

Install this AXON checkout. Reading the [archived measurements](../verification/scaling.csv)
requires no network or dataset. To rerun, use the same data cache as
[Block 12](ablation.md). Missing archives download automatically and are
checked against their SHA-256 digests. No Ket server is needed.

```sh
python -m pip install -e .
python benchmarks/scaling.py --report verification/scaling.csv
python -m unittest discover -s benchmarks
out=$(mktemp -d)/scaling.csv
python benchmarks/scaling.py --workers 2 --out "$out"
```

Use --data to set a different parent for the mnist and fashion cache
directories. The runner creates a new file and refuses to overwrite one.
It uses Unix fork. The report verifies stage metrics, the complete grid,
and exact agreement with the saved Block 12 balanced controls. Different
floating-point builds may produce different scores and fail that check.
The CSV is retained for inspection.

## Design

The 144 runs cross two datasets, six paired seeds, three memory budgets and
four replay counts. Three paired task orders rotate across the seeds.
All images, the 784–16–10 network, Adam rate .003, incoming batch order,
and optimizer step count follow Block 12. Each incoming image is visited
once. All ten classes are eligible during evaluation.

- Stage one has no replay. Later full batches contain 128 incoming rows
  plus 16, 32, 64 or 128 old rows. The last partial batch keeps the same
  replay count, so the ratios in the tables describe full batches.
- Each stage rebuilds a pool of 80, 160 or 640 old examples from nested
  per-class prefixes. This controls eligible exemplars, not total RAM.
  The harness retains historical training data. Balanced sampling draws
  one per available class in shuffled rounds without replacement.
- At 80 slots and 128 replay rows, all 80 examples appear once before
  another 48 are drawn without replacement. This is the only setting
  with within-batch repeats. The 160 and 640 slot runs avoid that issue.
- A larger replay count increases both the old examples' weight in the
  mean gradient and the number of training rows processed. This is an
  equal-update experiment, not an equal-compute comparison.

Final accuracy averages the five task accuracies after stage five.
Incoming averages tasks two through five immediately after each is learned.
Forgetting averages the best pre-final score minus the final score on
each of the first four tasks. The report shows sample SD and paired
percentage-point differences from 8:1 at the same budget. Step time
includes selection and training after stage one, excluding evaluation.
The archived run used six concurrent workers. Times depend on system load.

## Results

Mean final five-task accuracy (%) across six seeds. Ratios list incoming
rows first and replay rows second.

| Dataset | Slots | 8:1 | 4:1 | 2:1 | 1:1 |
|---|---:|---:|---:|---:|---:|
| MNIST | 80 | 28.71 | 48.08 | 62.23 | 72.53 |
| MNIST | 160 | 24.32 | 49.54 | 68.57 | 77.33 |
| MNIST | 640 | 27.34 | 47.16 | 70.23 | 83.49 |
| Fashion-MNIST | 80 | 25.68 | 31.07 | 47.54 | 60.56 |
| Fashion-MNIST | 160 | 27.87 | 32.44 | 47.66 | 63.38 |
| Fashion-MNIST | 640 | 26.63 | 31.96 | 50.72 | 64.38 |

At each budget, 1:1 beat 8:1 on final accuracy for all six seeds on both
datasets. The 36 paired comparisons reuse seeds and are correlated.
Increasing capacity alone at 8:1 showed no consistent benefit.

At 640 slots, moving from 8:1 to 1:1 reduced forgetting from 88.15 to
15.38 points on MNIST and from 88.17 to 38.38 on Fashion-MNIST.
Incoming accuracy fell from 97.59% to 95.02% and 96.66% to 94.05%
respectively. Mean time per update rose from 3.42 to 5.70 ms and
3.70 to 6.62 ms. These exploratory results support more replay under
this update budget. They do not establish an optimal ratio, equal-cost
superiority or generalization to other replay strategies.
