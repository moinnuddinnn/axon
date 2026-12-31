# Block 10 — What to keep and what to replay

With 20 slots, a uniform reservoir lacked one of eight old digits before
the final task in four of five seeds. A class-balanced reservoir retained
all eight in every seed. Balanced sampling alone cannot recover a missing
digit. Both learning rates reuse the same buffers.

## Run

Use the [Block 09](encoder.md) checkout and MNIST cache. The benchmark
downloads and verifies missing data. It runs in memory without a Ket server.

```sh
python -m unittest discover -s benchmarks
out=$(mktemp -d)
for lr in 0.003 0.03; do
    python benchmarks/retention.py --lr "$lr" --out "$out/$lr.csv"
done
```

Each run verifies 50 stage rows against Block 09. The two CSVs contain
600 stage rows from 120 five-task runs. The classes column counts distinct
old digits available at the start of each task. Stage one has no replay.

## Design

Use the same trainable 784–32–10 network, five seeds, data splits, task
order, updates and accuracy definitions as Block 09. Cross three retention
rules with two ways to sample eight old examples per update.

- **Prefix** reproduces Block 09 by selecting fixed per-digit prefixes from
  the original training data at each boundary. It requires historical access.
- **Reservoir** applies Algorithm R to all arriving rows. After filling B
  slots, row n replaces a uniformly selected stored row with probability B/n.
- **Balanced** uses one reservoir per class. When a digit first appears,
  shrink older quotas by uniform subsampling. Earlier arrivals get leftover
  slots. The quotas differ by at most one. This assumes enough slots for
  every digit and enough examples to fill each quota.

Both reservoirs admit each row once after completing its task. The current
task remains available until that boundary. Only retained old examples are
budgeted. The harness keeps the full dataset in memory for paired trials.

Random draws sample uniformly without replacement. Balanced draws shuffle
within classes and take one from each available class in random order per
round, skipping exhausted classes. The same frozen ordering as Block 09
preserves the original random baseline. Both methods see the entire pool.
No similarity cutoff or interference ranking is applied.

## Final accuracy across five seeds (%)

| Retention | Draw | .003 / 20 | .003 / 80 | .03 / 20 | .03 / 80 |
|---|---|---:|---:|---:|---:|
| Prefix | Random | 48.92 | 54.46 | 47.76 | 57.44 |
| Prefix | Balanced | 49.56 | 54.02 | 50.56 | 59.54 |
| Reservoir | Random | 45.42 | 54.86 | 47.50 | 54.02 |
| Reservoir | Balanced | 48.44 | 54.84 | 49.66 | 56.78 |
| Balanced | Random | 46.96 | 51.70 | 51.14 | 57.68 |
| Balanced | Balanced | 47.48 | 54.60 | 52.44 | 58.42 |

At .03 with 80 slots, balanced draws from the prefix pool gained 2.10
percentage points over the original random baseline. Paired differences
ranged from −16.1 to +13.5 points (sample SD 12.73). With both retention
and draws balanced the gain was 0.98 points (paired SD 3.86). Five seeds,
one task order and repeated use of the same test split limit these findings.
Treat the observed ranking as exploratory.

See [lower-rate rows](../verification/retention_base.csv) and
[higher-rate rows](../verification/retention_fast.csv). The console reports
sample SD, mean incoming-task accuracy, forgetting and paired changes
against prefix retention with random draws.
