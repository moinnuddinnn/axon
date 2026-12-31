# Block 08 — Split MNIST subset

Random replay had the highest mean final accuracy at both budgets and both
learning rates. Even the best observed mean was only 37.02%. The initial
training schedule left the model particularly slow to learn incoming digits.

## Reproduce

Install this branch and the local Ket Python client. Point --ket to a built
Ket executable. Each command starts its own temporary server. The first run
downloads [MNIST IDX files](https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz)
from the Google CVDF mirror and checks SHA-256 before decompression.
Alternatively pass --data with a directory containing the four original
compressed files. The default cache is ~/.cache/axon/mnist.

```sh
python -m pip install -e .
python -m pip install ~/Projects/ket/python
python -m unittest test_axon
python -m unittest discover -s benchmarks
out=$(mktemp -d)
for rate in 0.003 0.03; do
    python benchmarks/split_mnist.py --ket ~/Projects/ket/ket --lr "$rate" --out "$out/$rate.csv" &&
    python benchmarks/summarize_mnist.py "$out/$rate.csv"
done
```

## Results

Each entry averages five paired seeds. Final accuracy includes sample SD.
New is mean accuracy immediately after learning tasks 2–5. Drop is forgetting
in percentage points. For each of tasks 1–4 subtract final accuracy from its
best accuracy before stage 5, then average. Negative drops indicate gains.
The no-replay control is identical for both budgets. The summary script
also reports paired differences versus random, their SD and win/tie/loss counts.

| Later Adam rate | Replay | Budget | Final % ± SD | New % | Drop |
|---|---|---:|---:|---:|---:|
| .003 | None | 0 | 22.62 ± 2.83 | 10.15 | 19.50 |
| .003 | Random | 20 | 28.40 ± 2.03 | 7.58 | 6.65 |
| .003 | Similarity | 20 | 26.14 ± 2.02 | 4.08 | 14.82 |
| .003 | Interference | 20 | 24.32 ± 4.19 | 2.62 | 11.65 |
| .003 | Random | 80 | 29.46 ± 2.59 | 6.90 | 6.50 |
| .003 | Similarity | 80 | 23.10 ± 4.43 | 2.50 | 18.70 |
| .003 | Interference | 80 | 22.42 ± 4.58 | 0.90 | 15.93 |
| .03 | None | 0 | 13.78 ± 2.28 | 71.30 | 79.08 |
| .03 | Random | 20 | 35.52 ± 2.61 | 44.65 | 25.32 |
| .03 | Similarity | 20 | 20.36 ± 4.69 | 47.85 | 50.58 |
| .03 | Interference | 20 | 25.74 ± 3.84 | 41.73 | 37.80 |
| .03 | Random | 80 | 37.02 ± 4.14 | 39.85 | 21.32 |
| .03 | Similarity | 80 | 21.72 ± 5.86 | 46.38 | 46.05 |
| .03 | Interference | 80 | 19.68 ± 3.44 | 48.10 | 49.30 |

Raw stage matrices are available for the [initial run](../verification/mnist_base.csv)
and [exploratory higher rate](../verification/mnist_fast.csv). The latter
was chosen after seeing weak new-task acquisition on the initial test set.
It reuses those images, so treat it as exploratory. Five seeds and a single
digit order support descriptive comparisons only.

## Protocol and limits

- Sample 100 training images per digit without replacement per seed and
  keep a fixed 100 per digit from the official test split. Divide pixels by 255.
  Present digits in pairs 0/1 through 8/9. Score all ten outputs without task
  hints on every seen pair after each stage. Final averages weight pairs equally.
- Train a 784–32–10 tanh classifier on 0/1 for five epochs with Adam at .003,
  batch 16. Freeze the hidden layer, clone the checkpoint with optimizer state,
  then train each new pair for one pass of 25 batches of eight. Sequential sees
  only current rows. Each replay method adds eight old rows per update.
- Rebuild the old pool from nested per-class prefixes at each boundary,
  distributing the budget evenly with any remainder going to lower digits.
  This is a simulated exemplar limit. The harness holds the dataset in RAM
  and temporary Ket collections on disk, so the budget is not a RAM cap.
- Since all heads share one frozen encoder, compute one mean embedding per
  current batch and request the entire active pool from Ket once. Use the
  same ordered IDs and local input lookup for all replay methods. Random
  samples without replacement, similarity takes eight nearest, interference
  ranks the closest 16 against the current batch gradient using AXON's
  output-gradient cosine scorer. This isolates selection under shared retrieval.
- CSV times are cumulative milliseconds after the initial checkpoint. update_ms
  includes selection and optimization. search_ms is the shared query and lookup
  cost charged equally to replay policies. Pool construction and evaluation
  are excluded. These small pools do not test large-scale index speed.
- New-task failures make small forgetting scores hard to interpret. The frozen
  encoder only trained on two digits. Compare against a trainable encoder with
  refreshed keys and select hyperparameters on validation data in future runs.
