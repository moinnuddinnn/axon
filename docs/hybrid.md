# Block 11 — Diversity-aware interference replay

Hybrid selection improved mean final accuracy over conflict alone in three
settings. Balanced draws from the full prefix pool scored higher in all four.
Keep the simpler balanced baseline for future comparisons.

## Selection

For each candidate, sum three equally weighted terms. Pick the highest score,
remove that candidate and update the remaining scores until k are selected
or the pool is exhausted.

- Conflict is (1 − gradient cosine) / 2. An undefined cosine contributes 0.5.
- Diversity starts at 1. After the first pick, use the minimum (1 − embedding
  cosine) / 2 to any selected item.
- Coverage is 1 / (1 + previous picks of this class).

Ties favor the earlier conflict rank, then retrieval order. There is no
hard quota. The initial pick has no diversity or class preference. The
algorithm uses one gradient per candidate plus the current batch's gradient.
It re-encodes the shortlist once and updates nearest distances in O(knd)
time for n candidates of embedding width d. No pairwise matrix is stored.

## Reproduce

Use the local AXON checkout and Ket client. The first command after install
checks the public API with a temporary Ket server and checkpoint. The
benchmark uses the local exact cosine index and cached MNIST data, fetching
and verifying the original files if missing.

```sh
python -m pip install -e .
python benchmarks/check_hybrid.py --ket ~/Projects/ket/ket
python benchmarks/hybrid.py --out "$(mktemp -d)/hybrid.csv"
```

The [public API](API.md#hybrid-replay) uses a frozen encoder. As in
[Block 09](encoder.md), the benchmark trains both layers, refreshes the
index each step and measures conflict only on the output parameters.
Each eight-row incoming batch queries by its mean embedding. Select eight
of the nearest 16 old items. Each stage uses the same prefix pool as the
stored controls. Random and balanced draws access the entire pool. This
difference limits attribution of the results to the scoring rule alone.

## Mean final ten-class accuracy (%)

| Rate | Slots | Random | Balanced | Similarity | Conflict | Hybrid ± sample SD |
|---|---:|---:|---:|---:|---:|---:|
| .003 | 20 | 48.92 | 49.56 | 46.66 | 40.94 | 47.58 ± 7.57 |
| .003 | 80 | 54.46 | 54.02 | 44.12 | 34.26 | 50.18 ± 2.89 |
| .03 | 20 | 47.76 | 50.56 | 43.52 | 51.26 | 49.14 ± 10.16 |
| .03 | 80 | 57.44 | 59.54 | 35.22 | 35.66 | 45.78 ± 2.76 |

[Raw hybrid results](../verification/hybrid.csv) cover 20 runs and 100
stage rows. The summary pairs each seed with the saved Block 09 and
[Block 10](retention.md) results. At .003 with 80 slots, hybrid gained
15.92 points over conflict alone in the mean and won all five pairs. It
lost all five pairs to random replay at that budget and rate. The same
five seeds, fixed task order and MNIST subset were reused throughout.
These are exploratory estimates. A useful next check is varying shortlist
size while holding the sampling rule and retention policy fixed.
