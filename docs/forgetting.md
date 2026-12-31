# Block 07 — Forgetting after a class shift

Random replay scored highest on all five paired seeds. All replay methods
preserved old-class accuracy, with a cost to new-class accuracy. The extra
gradient computation did not improve on similarity in this small experiment.

## Reproduce

Install this AXON branch and the Ket Python client, then use a built local Ket
executable. A temporary server and data directory isolate the run from any
existing collections. Use a fresh output path.

```sh
out=$(mktemp -d)/scores.csv
python benchmarks/forgetting.py --ket ~/Projects/ket/ket --out "$out"
python verification/check_forgetting.py "$out"
```

The checker expects the default seeds 1–5. Numerical differences across
builds can change predictions. For additional seeds use --seeds N and inspect
the new CSV directly.

## Protocol

Each seed varies the data, sample order and model initialization. Four
Gaussian clusters sit at the corners (±1, ±1) with independent coordinate
standard deviation 0.45. The lower pair arrives first. AXON trains a 2–16–4
tanh classifier for ten epochs on 48 examples per old class, batch size 16.
Freeze the encoder and restore this exact checkpoint including Adam state
before each method. Use learning rate 0.01 throughout.

Each method receives the same 96 new rows in the same order, one update
per row. Replay draws two old rows per step from the same fixed pool of 12
training examples per old class. Random samples without replacement within
a step. Similarity takes the nearest two. Interference reranks the nearest
eight by output gradient cosine. Sequential sees only the new row, so the
number of optimizer steps matches but the total examples processed differs.

Evaluate all four outputs without task hints on independent held-out sets
of 200 rows per class. Forgetting is old accuracy before minus after, in
percentage points. Negative values indicate improvement. Balanced accuracy
averages old and new accuracy with equal weight. Initial old accuracy averaged
98.25%. See the [per-seed results](../verification/forgetting.csv).

| Method | Old % | Drop (pp) | New % | Balanced % ± sample SD | ms/step | Python peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 81.85 | 16.40 | 98.05 | 89.95 ± 2.81 | 0.016 | 0.1 |
| Random | 97.90 | 0.35 | 94.50 | 96.20 ± 0.90 | 0.029 | 0.7 |
| Similarity | 97.95 | 0.30 | 90.20 | 94.08 ± 1.88 | 2.515 | 27.0 |
| Interference | 97.85 | 0.40 | 90.15 | 94.00 ± 1.86 | 8.639 | 69.9 |

A second run reproduced all 20 accuracy rows. Timings include tracemalloc
and retrieval during the update loop. Random uses RAM, while the other
replay strategies make local Ket HTTP calls. Peak traced Python allocations
exclude pre-existing objects, native buffers and Ket. These measurements
cannot isolate ranking cost or establish total RAM requirements.

This is a synthetic two-stage pilot with a frozen encoder and a fixed replay
budget. Similarity and interference tied on balanced accuracy for three
seeds. Test additional datasets and matched retrieval costs before generalizing.
