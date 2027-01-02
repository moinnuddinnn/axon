# Changelog

## 1.3.0

- Added Adam and AdamW to CNN training, including resumable optimizer state.
- Added BatchNorm2D and Dropout2D with checkpointed statistics and random state.
- Added runtime AVX2 dispatch and opt-in POSIX threading for forward convolution.
- Added full MNIST and CIFAR-10 benchmarks, RGB numerical checks against PyTorch
  and a Linux comparison of latency, training throughput and peak process memory.
- Existing version 1 CNN checkpoints remain readable. Use AXON 1.3 for
  checkpoints containing adaptive optimizer state or the new layers.

## 1.2.0 (2027-01-02)

- Added native Conv2D, max and average pooling, NCHW tensors and dense input gradients.
- Added Python CNN inference, minibatch SGD, loss history and resumable checkpoints.
- Added optional Ket feature replay, MNIST subset experiments and PyTorch gradient and update checks.
- Replaced intermediate spatial activation lists with packed doubles.

## 1.1.0 (2027-01-01)

- Added paired replay-ratio and memory-capacity sweeps with reference validation.
- Added full-dataset replay ablations, paired accuracy reports and resource measurements.
- Added optional hybrid replay with gradient conflict, embedding diversity and class coverage.
- Added optional interference-aware replay and a read-only selection preview.
- Added ReplayMemory for optional Ket-backed retrieval and supervised replay across restarts.
- Reuse native training buffers across updates and add clear_workspace() for explicit release.
- Added dense layer freezing, trainable parameter counts and frozen checkpoint support.
- Added parameter_count(), parameters() and deterministic gradients() for inspecting dense networks.
- Added native ANN.encode() for hidden activations and ANN.train_batch() for one optimizer step.
- Added a headless replay example with optional Ket retrieval.
- Added optional estimator history, callbacks, validation early stopping and fitted summaries.
- Added a two-ring classification demo with an SVG decision map.

## 1.0.0

- Verified native outputs and updates against PyTorch in 63 configurations.
- Added allocator failure checks and gated cross-platform distribution builds.

## 1.0.0rc1

- Check estimator task and full layer dimensions against the native network on load.
- Reject invalid label metadata and mismatched binary and regression archives.
- Isolate integration-test checkpoints in temporary directories.
- Add MIT licensing, contribution guidance and Linux sanitizer checks.

## 0.9.0

Estimator archives, digits comparisons and distribution automation.

## 0.8.0

Runtime AVX2 dispatch, buffer reuse and finite-difference gradient testing.

## 0.7.0

CSV loading, held-out evaluation and training-only preprocessing.

## 0.6.0

Stateful optimizers, scheduling, clipping and resumable ANN3 checkpoints.

## 0.1.0 through 0.5.0

Initial dense network, standalone C engine, matrix operations and sequential layers.
