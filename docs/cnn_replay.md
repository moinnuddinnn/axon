# CNN replay on a balanced MNIST subset

Install AXON from this checkout and the optional Python client from Ket's
python directory, then run from the AXON root:

```sh
python benchmarks/cnn_replay.py --ket ~/Projects/ket/ket
```

The script starts a temporary local server and removes its collections on
exit. It uses checksum-verified MNIST files cached under ~/.cache/axon/mnist.
The sample is fixed across seeds (42 for sampling). Each digit contributes
50 examples from the training split and 20 from the official test split.

A 10-way softmax CNN trains on digits 0–4 for five epochs. Each method then
trains only the dense head for three epochs on digits 5–9. We use SGD at
0.08 and 16 new examples per step, including a shorter final batch. Random
and nearest each draw one old embedding per new image from the same 50 Ket
records (10 per old class), allowing repeats. Sequential uses no old records.
All runs share the same number of updates, not the same number of examples.
No task label or class masking is used at prediction time.

## Observed accuracy (%)

Seeds 41, 42 and 43 vary initialization and training order. Before stage two
the mean old-class accuracy was 97%. Balanced accuracy averages old and new
accuracy after stage two.

| Method | Old | New | Balanced | Balanced by seed |
|---|---:|---:|---:|---|
| Sequential | 6.33 | 80.33 | 43.33 | 41, 45.5, 43.5 |
| Random | 35.00 | 78.00 | 56.50 | 53.5, 59.5, 56.5 |
| Nearest | 36.33 | 78.33 | 57.33 | 53.5, 58.5, 60 |

Replay reduced forgetting but old-class accuracy still fell sharply.
Nearest tied, lost and won once each against random. These three runs on
a fixed small subset do not establish a retrieval advantage.
