# AXON Python API

Install with Python 3.11–3.14 and a C17 toolchain using `python -m pip install .`.
For a compatible wheel, install its path directly. No numerical package is needed at runtime.

## Tabular data

`Dataset(X, y, test_size=.2, validation_size=.1, seed=42, scale="standard", missing="mean")`
takes rectangular numeric rows and one target per row. All arguments after y are keyword-only.
`Dataset.from_csv(path, target="label", **options)` expects a UTF-8 header and keeps non-target columns in file order.
Choose standard, minmax or None for scale. Blank, NA, NaN and ? features use the training mean unless missing="error".
Split fractions are rounded per class. A holdout can be empty for tiny datasets.
Use `data.split(stratify=True)` to inspect indices. Use separate manual splits for temporal or grouped observations.

## Estimators

```python
import axon as ax
model = ax.Classifier([16, 8], activation="relu", seed=42)
model.fit(ax.Dataset.from_csv("examples/points.csv", target="group"), epochs=100)
model.save("points.axon")
restored = ax.load("points.axon")
print(restored.predict([[None, 2.0]]))
print(restored.score_data([[0, 2], [-2, 0]], ["top", "left"]))
```

Classifier and Regressor default to one hidden layer of width 32 and tanh.
Each fit creates a fresh native network, returns self and accepts train options.
Inspect loss_, classes_ and splits_. Classifier.predict_proba returns columns
in classes_ order. predict decodes labels or returns regression values.
evaluate("test") and evaluate("validation") require the original fit.
score_data(X,y) evaluates explicit data. Classification returns accuracy,
macro precision/recall/F1, labels and a confusion matrix with actual rows.
Regression returns mse, mae, rmse and r2 (None for a constant target).

Estimator archives contain JSON metadata and a native ANN3 checkpoint.
They preserve the fitted transform and plain scalar labels, excluding raw rows.
Use trusted same-platform checkpoints. After loading, supply new labeled rows
to score_data. Fit starts over. Use native ANN for continuing training.

## Native models

ANN([inputs, hidden, outputs], activation="tanh", task="auto", seed=42)
accepts 2–16 positive widths. Prefer explicit binary, multiclass or regression.
Auto infers from first training targets and can misinterpret soft labels.
Use Sequential([Dense(2,8,"relu"), Dropout(.2), Dense(8,1,"sigmoid")])
for mixed layers. Hidden activations are tanh, relu or sigmoid.
Dense init is auto, he_uniform or xavier_uniform. Dropout rates are in [0,1).
Output/loss pairs are sigmoid/binary_cross_entropy, softmax/cross_entropy,
linear/mse. Sequential accepts keyword seed and optional matching loss.

train(X,y,epochs=1000,lr=.01,batch=32,verbose=False) returns last epoch
mean pre-update loss. Keyword optimizer accepts adam, adamw, sgd, momentum,
nesterov, adagrad or rmsprop. clip_norm and inverse-time decay default to zero.
weight_decay is for AdamW only. reset=True resets moments and step.
predict returns probabilities or regression outputs. save(path) and ax.load(path)
preserve optimizer and shuffle state across completed epochs.

## Feature extraction and incremental updates

Use the same native ANN instance across updates. Classifier.fit creates a
fresh network. For class-incremental classification, choose a fixed output
width for all classes and keep the input preprocessing and label IDs stable.

```python
import axon

net = axon.ANN([2, 8, 4, 3], activation="tanh", task="multiclass", seed=42)
X = [[1, 0], [0, 1]]
loss = net.train_batch(X, [0, 1], optimizer="adam", lr=.003)
keys = net.encode(X)            # two rows of width 4
early = net.encode(X, layer=0) # two rows of width 8
net.train_batch([[.7, .7], X[0]], [2, 0])
```

- `encode(X, layer=-1)` returns a list of lists even for a one-unit layer.
  Only hidden dense layers count. Python indices begin at 0 and accept
  negatives from the end. Input, Dropout declarations and the output head
  are excluded. A network with no hidden layers raises ValueError.
  Inference stops at the requested activation, disables dropout and leaves
  the RNG and optimizer unchanged. Embeddings are not normalized. Check for
  zero vectors before cosine indexing. Recompute stored keys after training
  changes the encoder or use a separate frozen snapshot for retrieval.
- `train_batch(X, y, *, lr, optimizer, clip_norm, decay, weight_decay, reset)`
  accepts the same optional optimizer keywords as train. It performs exactly
  one shuffled full-batch step and returns the mean loss before the update.
  The regular train batch size is preserved. Other optimizer settings persist.
  Changing optimizer or passing reset=True resets the optimizer state.
  This convenience method reuses the existing training and allocation path.
- The example in [examples/replay.py](../examples/replay.py) selects two old
  examples, then trains on the original inputs and labels alongside a new
  example. Run `python examples/replay.py` after installing this checkout.
  The optional `--ket` mode requires the [Ket SDK](https://github.com/moinnuddinnn/ket/tree/main/python)
  and a local server on port 8080. Each invocation creates a new persistent
  demo collection. Use a disposable server working directory.

## Parameter and gradient inspection

```python
import axon

net = axon.ANN([2, 8, 3], activation="tanh", task="multiclass", seed=42)
weights = net.parameters()
gradient = net.gradients([[1, .1], [.1, 1]], [0, 1])
assert len(weights) == len(gradient) == net.parameter_count() == 51
```

- `parameter_count()` counts all scalar weights and biases, excluding optimizer
  buffers. It does not copy the parameter vector.
- `parameters()` returns a flat list of Python floats. Each dense layer contributes
  its weight matrix in row-major order (outputs × inputs), then its biases.
  With the example above, the first 16 entries are input weights, the next 8
  are hidden biases, then 24 output weights and 3 output biases.
- `gradients(X, y)` returns a new list in the same order, containing the
  derivative of mean batch loss with dropout disabled. No clipping, weight
  decay or optimizer transformation is applied. With an unresolved auto task
  the loss is inferred for this call only. Choose an explicit task for replay.
  Inputs and targets follow the same conventions as train. Pass a one-row
  batch for one example's gradient. This call allocates scratch space for all
  rows, so use small batches for large networks.

Both lists are independent copies. Editing them has no effect on the model.
Inspection leaves parameters, optimizer state and RNG unchanged.

Run `python examples/interference.py` after installing this checkout. A negative
gradient dot product means a sufficiently small plain SGD step on the new
example would increase the old loss to first order. Cosine measures direction
only. The example does not predict the actual loss change under Adam or
establish that gradient-based replay reduces forgetting.

## Persistent replay with Ket

Install the optional Ket Python client from your local Ket checkout and run
its server on localhost port 8080. From an installed AXON checkout run

```sh
demo=$(mktemp -d)
python examples/replay_memory.py "$demo"
python examples/replay_memory.py "$demo"
```

The first process saves a checkpoint and namespace in the demo directory.
The second recovers examples from Ket, updates the head and saves the model.
Keep Ket's data directory across restarts. Each fresh demo creates a persistent
collection. Use only trusted local data and a dedicated directory.

```python
# For a trained two-input multiclass model with one hidden layer
net.freeze(0)
memory = axon.ReplayMemory(net, "trial1", create=True)
record_id = memory.add([1, .1], 0)
net.save("trial.ann")

# Later
net = axon.load("trial.ann")
memory = axon.ReplayMemory(net, "trial1")
loss, samples = memory.train_step([.7, .7], 2, k=2, lr=.01)
```

Use binary or multiclass models with all hidden layers frozen. Use a new
namespace when preprocessing or label meanings change. The collection name
includes a fingerprint of the topology, task, hidden activations and hidden
parameters. Each operation checks the encoder, costing a pass over its weights.
An encoder change requires repopulating a new collection.

Ket stores a normalized embedding and plaintext JSON input/label pair in each
record's title. The tag identifies the encoder. Keep inputs small enough for
Ket's 1 MiB request limit. No retention limit or deduplication is applied.
Use search(features, k) for ranked samples alone. train_step mixes the current
row with up to k neighbors, returns pre-update loss and samples, and never
inserts automatically. Call add explicitly after retrieval to retain a row.
Retrieval uses one search plus one read per hit. Use a single writer.
Checkpoint saves and Ket writes are separate operations.

### Interference-aware replay

Run `python examples/interference_replay.py "$demo"` with the directory from
the persistent replay example and the same Ket server. The example updates
an in-memory model once and leaves the saved checkpoint and records intact.

```python
options = dict(strategy="interference", candidates=8, k=2)
preview = memory.select([.7, .7], 2, **options)
loss, samples = memory.train_step([.7, .7], 2, **options)
```

Both calls default to similarity. select previews the decision without training.
For interference, Ket first retrieves a similarity shortlist (default 4 times k,
capped at 1000). Choose a candidate count between k and 1000. AXON computes the current
example's gradient and one per candidate, comparing only the trainable output
weights and biases. ReplaySample.score retains Ket similarity. gradient_cosine
is the cosine between the two output gradients. Smaller values rank first,
with ties in Ket order. A zero candidate gradient goes last. A zero current
gradient falls back to similarity. Undefined or uncomputed cosines are None.
Selection still fills up to k slots if all gradients agree.

A negative dot product predicts an increase in the old example's loss for
a sufficiently small plain SGD step on the current example alone. Cosine
ignores magnitude. Actual mixed batches and adaptive optimizers can behave
differently. Evaluate forgetting separately on held-out data. Searching
only a shortlist can miss conflicting examples outside it.


### Hybrid replay

```python
options = dict(strategy="hybrid", candidates=16, k=8)
preview = memory.select(features, label, **options)
loss, samples = memory.train_step(features, label, **options)
```

Hybrid uses the same Ket shortlist and output gradients as interference
replay. It greedily adds one example at a time, rewarding gradient conflict,
embedding distance from the nearest already selected example and classes
with fewer selections. Class coverage is a soft preference. Only classes
present in the shortlist can be selected. The default shortlist has 4k
entries capped at 1000. Similarity remains the default strategy.

ReplaySample.score remains Ket similarity. gradient_cosine reports the
gradient comparison when defined. Preview does not update the model.
See [the selection rule and experiment](hybrid.md) for details.

## Training workspace

Each model caches native activations, deltas, parameter gradients and shuffle
indices across train and train_batch calls. Batch buffers grow to the largest
effective batch and the shuffle buffer to the largest row count. Growth may
temporarily hold old and new buffers together. Use `net.clear_workspace()`
between calls to release the cache after large jobs. The next update rebuilds
it automatically. This leaves weights, optimizer state and RNG intact.
Checkpoints exclude the cache. Python input conversion, separate gradient
inspection and optimizer resets can still allocate.

Rebuild native consumers against the updated Axon struct. Do not train the
same instance concurrently. Native callers can use axon_clear_workspace
between updates. axon_free releases all buffers.

On Linux with GNU ld, measure direct native calloc calls and CPU time from
the repository root. The benchmark uses 100,000 steps after one warmup,
a 2–8–1 network and three rows. Timings depend on the machine.

```sh
gcc -O3 -std=c17 verification/workspace.c axon_core.c matrix.c optimizer.c -lm -Wl,--wrap=calloc -o /tmp/axon-workspace
/tmp/axon-workspace
```

## Freezing dense layers

Run `python examples/frozen_encoder.py` to adapt a classifier after reloading a checkpoint.
For a network with one hidden layer, call `net.freeze(0)` before training the head.
Inspect `net.frozen_layers()` and `net.trainable_parameter_count()`.
Call `net.unfreeze(0)` to resume training both layers.

Indices count dense layers from zero, including the output (-1). Dropout has no
index. To keep Ket keys stable, freeze every layer through the one used by
`encode` and keep preprocessing fixed. Recompute keys if the encoder changes.
Stable keys alone do not guarantee stable predictions.

Frozen layers disable their own dropout and skip clipping, updates and weight
decay. Backpropagation still reaches earlier layers. Inspection via `gradients`
returns the full gradient. Training requires at least one trainable layer.
Optimizer moments pause while the global step continues. Changing optimizers
or explicitly resetting state still resets the optimizer.

Frozen checkpoints use ANN4 and require a reader with freezing support.
Unfrozen saves still use ANN3. Older ANN1–3 files load with no layers frozen.

## Monitoring training

```python
model = ax.Classifier([16, 8])
model.fit(data, epochs=300, patience=15, min_delta=.001, callbacks=[print])
print(model.summary(), model.best_epoch_)
```

For Classifier and Regressor, pass `history=True`, callbacks or patience to
collect `history_`. Each callback receives a separate dictionary after each
epoch with one-based `epoch`, native training `loss` and post-update `val_loss`.
Validation uses MSE or mean negative log probability of the true class
(probability floor 1e-15). No validation rows gives None. Test rows are excluded.

With positive integer patience, validation rows are required. Training stops
after that many epochs without beating the reference loss by more than
`min_delta` (default zero). The reference updates on significant improvements.
The lowest validation loss always determines `best_epoch_`. Only patience
restores that checkpoint, including when the epoch limit is reached.
Monitoring runs one native epoch per call and early stopping uses a temporary
checkpoint. It can cost more than the default single training call.
History and best epoch are reset on refit and excluded from saved archives.
Fitted and loaded models support `summary()` with task, widths and parameter count.

## CNN inference and training

Build a model with `Sequential` starting with `Conv2D`, followed by convolution
or pooling layers, one `Flatten()`, and a dense head. See
[the runnable example](../examples/cnn.py). The weights are randomly initialized.
Use minibatch training to update the whole CNN. For replay, see the frozen encoder API below.

Pass a rectangular batch to `model.predict(images)` in NCHW order
(batch, channels, height, width). For one grayscale image use `[[image]]`,
where image is a list of pixel rows. The first successful prediction fixes
the channel count and spatial dimensions. Batch size may vary.

- `Conv2D(in_channels, out_channels, kernel_size, stride=1, padding=0, activation="linear")`
  accepts linear or relu activation. Padding adds zeros on both sides of each axis.
- `MaxPool2D(kernel_size, stride=None)` and `AvgPool2D(kernel_size, stride=None)`
  default to stride equal to window size and discard incomplete windows.
- Kernels, strides and padding accept integers or (height, width) pairs.
- After flattening, `Dense(10, activation="softmax")` infers the input width.
  Explicit `Dense(inputs, outputs)` is still supported. Width checks occur on
  first prediction. The maximum flattened width is 100,000.

Spatial kernels run in C17. Packed double buffers carry activations between spatial layers. No NumPy or PyTorch installation is needed.

### CNN training

```python
loss = model.train(images, labels, epochs=5, batch=32, lr=0.1, verbose=True)
print(model.loss_history)
```

Each epoch shuffles using a model-local generator unless `shuffle=False`.
Each minibatch updates convolution and dense parameters together. The return
value is the final epoch's sample-weighted mean of pre-update losses.
History persists across calls. Softmax accepts class indices or probability
vectors, sigmoid takes binary targets and linear uses mean squared error.
Use Dropout2D before Flatten for channel dropout. Completed batches
remain applied if a later batch fails. Keep inputs in rectangular NCHW order.

Run `python benchmarks/cnn_mnist.py` after installing the checkout. This
downloads checksum-verified MNIST files into ~/.cache/axon/mnist and uses
100 training and 20 held-out test examples per class. This small CPU run
checks learning behavior. It is not a full-dataset benchmark.

### CNN replay with a frozen encoder

After initial training, install the optional Ket Python client and start a
local Ket server. Use a new collection name on first creation.

```python
from axon import CNNReplayMemory

memory = CNNReplayMemory(model, "digits", create=True)
ids = [memory.add(image, int(label)) for image, label in zip(old_X, old_y)]
loss, used = memory.train_batch(new_X, new_y, k=1, lr=0.08)
```

Use a softmax CNN without dense-head dropout, CHW images and integer class labels.
`model.encode(X)` returns the flattened features before the first dense layer.
Ket stores these vectors and class indices, not raw images. Treat embeddings
as sensitive data. A zero vector cannot be indexed or used for cosine search.

`memory.train_batch` updates only the dense head. It retrieves k neighbors per
new image, allows duplicate hits and returns the loss and selected IDs. Pass
`ids=[...]` for explicit records or `ids=[]` to train without replay. Use
`memory.search(image, k=2)` to inspect hits. ReplaySample.features contains
the stored embedding. Reopen with create=False and the same encoder and label
mapping. Keep the mapping consistent yourself. Calling model.train can change
the encoder and invalidate the collection. Rebuild memory if that happens.
Ket persistence does not save the CNN itself.

Run [the two-stage MNIST comparison](cnn_replay.md) to compare strategies.


### CNN checkpoints

After the first prediction, encoding or training step, use
`model.save("digits.axon")` and `restored = axon.load("digits.axon")`.
The archive contains spatial weights and geometry, the native dense head,
loss history and shuffle state. Saving replaces the destination atomically.
Use trusted checkpoints on compatible platforms. Nonzero dense-head dropout is
unsupported. To reproduce the next epoch, pass the same data in the same
order and reuse the training arguments. The archive excludes training data
and Ket records. Reopen the existing collection against the restored model
before further encoder updates.

### CNN optimizers (1.3 development branch)

```python
model.train(images, labels, optimizer="adamw", weight_decay=0.01,
            lr=0.001, batch=32, epochs=5)
model.save("trained.axon")
model = axon.load("trained.axon")
model.train(images, labels, optimizer="adamw", weight_decay=0.01, lr=0.001)
```

Pass the same optimizer on each call. The default remains `"sgd"`.
Both `"adam"` and `"adamw"` use betas (0.9, 0.999) and epsilon 1e-8.
Only AdamW accepts nonzero decoupled weight decay (default zero), applied
to kernels, dense weights and biases. The step counter advances once per
batch. Changing optimizer, passing `reset=True`, or making an SGD replay
update clears previous adaptive state. Changing the learning rate keeps it.

Adaptive checkpoints store first and second moments and step count in a
version 2 archive. Use a compatible 1.3 build to load them. Existing version
1 CNN archives remain readable. Training arguments are supplied on each call.

### BatchNorm2D (1.3 development branch)

```python
from axon import Sequential, Conv2D, BatchNorm2D, MaxPool2D, Flatten, Dense

model = Sequential([
    Conv2D(1, 8, 3), BatchNorm2D(8), MaxPool2D(2),
    Flatten(), Dense(10, activation="softmax")
])
```

Use `BatchNorm2D(channels, eps=1e-5, momentum=0.1)` after a spatial layer.
It learns a scale and offset per channel. A convolution's built-in activation
runs before the following normalization layer. During training each channel
needs at least two values across batch and spatial dimensions, including the
last minibatch. A 1×1 feature map therefore needs at least two images.

Training normalizes with population variance. Running statistics use the
sample variance and update as (1 − momentum) × old + momentum × batch.
Prediction, encoding and replay use the stored statistics without updating
them. Checkpoints preserve statistics and affine parameters. Use the 1.3
development build when loading models containing this layer.

### Spatial dropout (1.3 development branch)

```python
from axon import Sequential, Conv2D, BatchNorm2D, Dropout2D, MaxPool2D, Flatten, Dense

model = Sequential([
    Conv2D(1, 8, 3), BatchNorm2D(8), Dropout2D(0.25),
    MaxPool2D(2), Flatten(), Dense(10, activation="softmax")
], seed=42)
```

Place `Dropout2D(rate=0.5)` after a spatial layer and before `Flatten()`.
The rate must be in [0, 1). During training each image and channel gets one
independent decision. The whole channel is zeroed or scaled by 1/(1-rate).
Backward uses the same mask and scale. A rate of zero is an identity.

Prediction, encoding and Ket replay bypass spatial dropout. A model-local
generator keeps masks independent of the shuffle sequence. Saving preserves
its state so a restored model can reproduce the next training call. Use
the matching development build to read checkpoints with spatial dropout.
The existing dense-only Dropout layer remains separate.
