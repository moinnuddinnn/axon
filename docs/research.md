# How replay volume and selection affect forgetting in AXON

**Experimental report · AXON 1.1 release candidate**
[Data snapshot](https://github.com/moinnuddinnn/axon/tree/52d9d37f4259883042036f794764627812fccf9c/verification) · [Audit script](../benchmarks/audit_results.py) · [Reproduction instructions](#reproduce-the-analysis)

## Summary

How much does a classifier remember after it learns four more pairs of
classes? In our strongest matched comparison, increasing the number of
remembered examples per update from 16 to 128 improved final accuracy in
all 36 dataset, capacity and seed combinations. At 640 memory slots the
mean gain was **56.15 percentage points on MNIST** and **37.75 points on
Fashion-MNIST**. This also increased mean time per update by 67% and 79%,
respectively. We held the number of optimizer steps fixed.

A separate experiment at 16 replay examples per update tested whether
gradient conflict, diversity and class coverage could identify better
memories. Giving the hybrid scorer access to the entire pool helped on
average, but simple class-balanced or random sampling led on each dataset.
The experiments leave open whether sophisticated selection helps at higher
replay volumes.

![Mean final accuracy versus incoming-to-replay ratio for three memory capacities on MNIST and Fashion-MNIST](replay-ratio.svg)

*Each point averages six runs. The left axis shows final accuracy. Moving
right increases the replay batch while holding the incoming batch fixed.*

## Design and measurements

We used all 60,000 training and 10,000 test images from each dataset at
28 × 28 resolution. Each of five tasks introduced two classes. The three
orders were 01/23/45/67/89, 89/67/45/23/01 and 45/01/89/23/67, with two
seeds per order. Within a seed, conditions shared initialization, incoming
examples, task order and test images. We evaluated all ten outputs without
task hints, including when a class had not been introduced.

AXON trained a 784–16–10 dense network with a tanh hidden layer and Adam
at 0.003. Each image appeared once in the incoming stream. After the first
task, every update mixed up to 128 new images with a fixed number of old
images. Task-ending partial batches therefore had a higher replay fraction.
The pool used nested, approximately class-balanced samples of previously
seen training images. It was reconstructed at task boundaries, which
requires historical access. The memory limit applies to eligible examples.

Let A(i,j) be accuracy on task j after stage i. Each task score averages
over its test examples. We used three complementary measurements.

- **Final accuracy** averages A(5,j) over all five tasks, giving tasks equal weight.
- **Incoming accuracy** averages A(j,j) for tasks 2 through 5.
- **Forgetting** averages the difference between each earlier task's highest
  score before stage 5 and its final score. A negative value indicates improvement.

A model can show little forgetting if it never learned an earlier task.
Reporting all three metrics makes that failure visible.

## Experiment 1 — Which memories should be selected?

The [selection experiment](ablation.md) used 80 slots, 16 replay examples
and ten policies. The hybrid rule combined the cosine conflict of output
gradients, distance from the nearest already selected embedding and a
preference for underrepresented labels. Embeddings were recomputed as the
encoder changed. The following values are mean final accuracy ± sample SD.

| Policy | MNIST | Fashion-MNIST |
|---|---:|---:|
| No replay | 18.14 ± 3.91 | 18.55 ± 4.39 |
| Random | 26.67 ± 5.54 | **26.94 ± 7.78** |
| Balanced | **28.71 ± 3.82** | 25.68 ± 7.38 |
| Hybrid, nearest 32 | 18.43 ± 3.98 | 21.57 ± 3.22 |
| Hybrid, all 80 | 26.34 ± 7.28 | 23.52 ± 5.30 |

Widening the shortlist gained 7.91 points on MNIST and 1.96 on
Fashion-MNIST. Removing any single scoring term improved the mean on
MNIST but reduced it on Fashion-MNIST. Hybrid selection over all 80
examples took roughly 8 ms per update, compared with less than 0.1 ms
for balanced or random draws. These are local measurements under concurrent
load. The full benchmark used exact in-process search. Separate live Ket
checks verified retrieval and replay integration. These times do not measure
Ket latency.

## Experiment 2 — How often should memories be replayed?

The [scaling experiment](scaling.md) used balanced sampling throughout.
The table gives the paired change in final accuracy from 8:1 to 1:1,
in percentage points. SD describes variation in the six within-seed
differences. Each row uses the same memory size at both endpoints.

| Dataset | Slots | 8:1 | 1:1 | Paired gain ± SD |
|---|---:|---:|---:|---:|
| MNIST | 80 | 28.71% | 72.53% | +43.81 ± 4.38 |
| MNIST | 160 | 24.32% | 77.33% | +53.01 ± 3.56 |
| MNIST | 640 | 27.34% | 83.49% | +56.15 ± 6.06 |
| Fashion-MNIST | 80 | 25.68% | 60.56% | +34.89 ± 4.52 |
| Fashion-MNIST | 160 | 27.87% | 63.38% | +35.51 ± 4.54 |
| Fashion-MNIST | 640 | 26.63% | 64.38% | +37.75 ± 4.70 |

At 80 slots the 128-example replay batch repeated 48 items after exhausting
the pool. Both larger capacities allowed sampling without replacement.
The gains persisted at both capacities. Increasing capacity alone yielded
no consistent improvement at 8:1.

### What changed at 640 slots?

| Dataset | Incoming accuracy | Forgetting (points) | Mean ms per update |
|---|---:|---:|---:|
| MNIST | 97.59% → 95.02% | 88.15 → 15.38 | 3.42 → 5.70 |
| Fashion-MNIST | 96.66% → 94.05% | 88.17 → 38.38 | 3.70 → 6.62 |

The gain came with a small reduction in immediate learning and a large
improvement in retention. Fashion-MNIST still lost 38.38 points on average
from earlier peaks. Even the best observed setting left substantial forgetting.

## Interpretation and limits

These are exploratory results from one small CPU architecture. We reused
test sets during development. The 36 comparisons share seeds and data,
and the two experiments share 12 balanced control runs. They cannot be
counted as independent replications. Task order is coupled to seed. The
reported SDs are descriptive, and we make no statistical significance claim.

At 1:1 the model processes 256 rows per full step versus 144 at 8:1.
The study cannot separate the effect of more repeated examples from
greater gradient weight on old data. A useful next experiment would fix
the number of processed rows and compare loss reweighting against increased
sampling, with hyperparameters chosen on a validation split.

## Reproduce the analysis

From a checkout with AXON installed, run the following commands. The first
three read archived files only. The fourth regenerates the figure.

```sh
python benchmarks/audit_results.py
python benchmarks/report_ablation.py verification/ablation.csv
python benchmarks/scaling.py --report verification/scaling.csv
python benchmarks/audit_results.py --write-figure
```

The audit checks the archived grids, paired controls, metrics and figure.
It does not retrain the models. For full training commands see
[selection](ablation.md) and [scaling](scaling.md). Earlier exploratory
work used [synthetic data](forgetting.md), a [digit subset](split_mnist.md),
[encoder updates](encoder.md), [retention policies](retention.md) and
[hybrid selection](hybrid.md). Their protocols differ from the full runs.
