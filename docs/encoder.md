# Block 09 — Does training the encoder help?

With 80 old examples and random replay at .03, unfreezing improved mean
final accuracy from 37.02% to 57.44%. At that same rate without replay,
accuracy fell from 13.78% to 11.20%. The model learned new digits much
faster but often lost old ones.

## Reproduce

Install the branch and the local Ket client as in [Block 08](split_mnist.md).
The default path uses exact in-memory retrieval and the same MNIST cache.
Each output must be a new file.

```sh
out=$(mktemp -d)
for lr in 0.003 0.03; do
    python benchmarks/encoder.py --lr "$lr" --out "$out/train-$lr.csv"
    python benchmarks/encoder.py --lr "$lr" --frozen --out "$out/control-$lr.csv"
done
python benchmarks/check_refresh.py --ket ~/Projects/ket/ket
```

The frozen flag checks every stage against Block 08. Differences in floating
point execution across machines can change predictions. The live check runs
seed 1, budget 20, rate .003 through five tasks. It checks 200 rankings,
including every score, and compares the 20 stage rows with the saved run.
For live checks on the entire grid, add --ket ~/Projects/ket/ket to either
encoder command. This writes one record per key per refresh and is slower.

## Design

Keep the [previous protocol](split_mnist.md) including data, initial optimizer
state and stream order. Unfreeze the 32-unit tanh layer after training on
0 and 1. Each similarity and interference model now has its own index.
Before each lookup, re-encode every active exemplar and compute the query
with that same model. In live mode each task gets a fresh temporary collection.
Insert on first lookup, then update the same Ket IDs and verify the ordering
and scores against local cosine search. A mismatch aborts the trial.
The benchmark owns these temporary indexes. The persistent ReplayMemory API
still requires a frozen encoder to protect stored collections.

Random sampling uses the original frozen ordering to keep draws paired.
Interference still ranks 16 candidates by the final 330 output parameters
only, selecting eight. Both layers receive training updates. This holds the
scoring rule constant but leaves encoder gradient conflict unmeasured.

## Mean final ten-class accuracy (%)

| Rate | Memory | Method | Frozen | Trainable | Paired change ± sample SD (pp) |
|---|---:|---|---:|---:|---:|
| .003 | 0 | Sequential | 22.62 | 15.00 | −7.62 ± 4.13 |
| .003 | 20 | Random | 28.40 | 48.92 | +20.52 ± 2.36 |
| .003 | 20 | Similarity | 26.14 | 46.66 | +20.52 ± 5.54 |
| .003 | 20 | Interference | 24.32 | 40.94 | +16.62 ± 4.79 |
| .003 | 80 | Random | 29.46 | 54.46 | +25.00 ± 3.08 |
| .003 | 80 | Similarity | 23.10 | 44.12 | +21.02 ± 4.73 |
| .003 | 80 | Interference | 22.42 | 34.26 | +11.84 ± 8.13 |
| .03 | 0 | Sequential | 13.78 | 11.20 | −2.58 ± 3.12 |
| .03 | 20 | Random | 35.52 | 47.76 | +12.24 ± 6.47 |
| .03 | 20 | Similarity | 20.36 | 43.52 | +23.16 ± 10.32 |
| .03 | 20 | Interference | 25.74 | 51.26 | +25.52 ± 5.40 |
| .03 | 80 | Random | 37.02 | 57.44 | +20.42 ± 6.24 |
| .03 | 80 | Similarity | 21.72 | 35.22 | +13.50 ± 11.94 |
| .03 | 80 | Interference | 19.68 | 35.66 | +15.98 ± 7.26 |

Raw matrices for [.003](../verification/encoder_base.csv) and
[.03](../verification/encoder_fast.csv) also work with benchmarks/summarize_mnist.py.
At .03 with 20 memories interference beat random on three of five seeds
(mean difference +3.50 pp, sample SD 7.80 pp). This is exploratory. The same
test subset informed earlier choices, only one task order was tested, and
the strongest observed configuration still lost 40.77 points from earlier
tasks' peaks. The experiment measures this small-data setting only.
