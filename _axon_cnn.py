"""NCHW model declarations and inference using AXON's native kernels."""
from dataclasses import dataclass
from math import prod, sqrt, isfinite
from random import Random
from ann import _spatial, _batchnorm, _dropout2d


def _pair(value, minimum=1):
    pair = value if isinstance(value, tuple) else (value, value)
    if len(pair) != 2 or any(type(i) is not int or not minimum <= i <= 100000 for i in pair):
        raise ValueError("invalid spatial dimension")
    return pair


@dataclass(frozen=True)
class Conv2D:
    in_channels: int
    out_channels: int
    kernel_size: int | tuple
    stride: int | tuple = 1
    padding: int | tuple = 0
    activation: str = "linear"

    def __post_init__(self):
        _pair((self.in_channels, self.out_channels))
        _pair(self.kernel_size)
        _pair(self.stride)
        _pair(self.padding, 0)
        if self.activation not in ("linear", "relu"):
            raise ValueError("Conv2D requires linear or relu")


@dataclass(frozen=True)
class BatchNorm2D:
    channels: int
    eps: float = 1e-5
    momentum: float = 0.1

    def __post_init__(self):
        _pair((self.channels, 1))
        if (type(self.eps) not in (int, float) or not isfinite(self.eps) or self.eps <= 0
                or type(self.momentum) not in (int, float) or not 0 <= self.momentum <= 1):
            raise ValueError("expected finite eps > 0 and momentum in [0, 1]")


@dataclass(frozen=True)
class Dropout2D:
    """Independently suppress entire channels per image during training."""
    rate: float = 0.5

    def __post_init__(self):
        if type(self.rate) not in (int, float) or not 0 <= self.rate < 1:
            raise ValueError("Dropout2D rate must be in [0, 1)")


@dataclass(frozen=True)
class MaxPool2D:
    kernel_size: int | tuple
    stride: int | tuple | None = None

    def __post_init__(self):
        _pair(self.kernel_size)
        if self.stride is not None:
            _pair(self.stride)


@dataclass(frozen=True)
class AvgPool2D(MaxPool2D):
    pass


@dataclass(frozen=True)
class Flatten:
    pass


def _batch(images):
    shape = []
    flat = []

    def visit(node, depth):
        if isinstance(node, (str, bytes)) or not len(node):
            raise ValueError("expected nonempty NCHW data")
        if len(shape) == depth:
            shape.append(len(node))
            if prod(shape) > 50_000_000:
                raise ValueError("batch too large")
        if len(node) != shape[depth]:
            raise ValueError("ragged NCHW batch")
        if depth == 3:
            # Shape is validated through W. Convert a row without a Python
            # function call per pixel, preserving float() and iteration order.
            flat.extend(map(float, node))
            return
        for child in node:
            visit(child, depth+1)

    try:
        visit(images, 0)
    except TypeError as exc:
        raise ValueError("expected a numeric NCHW batch") from exc
    return tuple(shape), flat


class CNN:
    """Minibatch SGD model. First successful prediction fixes the CHW dimensions."""

    def __init__(self, layers, seed, loss):
        from axon import Dense, Dropout
        if sum(isinstance(l, Flatten) for l in layers) != 1:
            raise ValueError("use exactly one Flatten before the dense head")
        split = next(i for i, l in enumerate(layers) if isinstance(l, Flatten))
        self._head = layers[split+1:]
        if not self._head or not isinstance(self._head[0], Dense) or not all(
                isinstance(l, (Dense, Dropout)) for l in self._head):
            raise ValueError("Flatten must be followed by a dense head")
        self._ops = []
        self._norms = {}
        self._rates = {}
        self._drop_rng = Random(f"axon.dropout2d:{seed}")
        self.loss_history = []
        self._adaptive = None
        self._rng = Random(seed)
        self._channels = channels = layers[0].in_channels
        self._seed, self._loss = seed, loss
        self._shape = self._dense = None
        rng = Random(seed)
        for layer in layers[:split]:
            if isinstance(layer, Conv2D):
                if channels != layer.in_channels:
                    raise ValueError("Conv2D channel mismatch")
                kh, kw = _pair(layer.kernel_size)
                fan = channels*kh*kw
                channels = layer.out_channels
                if fan*channels > 50_000_000:
                    raise ValueError("too many kernel weights")
                mode = int(layer.activation == "relu")
                bound = sqrt(6 / (fan if mode else fan + channels*kh*kw))
                weights = [rng.uniform(-bound, bound) for _ in range(channels*fan)]
                bias = [0.0]*channels
                stride, pad = _pair(layer.stride), _pair(layer.padding, 0)
            elif isinstance(layer, Dropout2D):
                if layer.rate:
                    self._rates[len(self._ops)] = layer.rate
                    self._ops.append(((channels,1,1,1,1,0,0,5), None, None))
                continue
            elif isinstance(layer, BatchNorm2D):
                if layer.channels != channels:
                    raise ValueError("BatchNorm2D channel mismatch")
                self._norms[len(self._ops)] = (layer.eps, layer.momentum,
                                               [0.]*channels, [1.]*channels)
                self._ops.append(((channels,1,1,1,1,0,0,4), [1.]*channels, [0.]*channels))
                continue
            elif isinstance(layer, MaxPool2D):
                kh, kw = _pair(layer.kernel_size)
                stride = (kh, kw) if layer.stride is None else _pair(layer.stride)
                pad = (0, 0)
                mode = 3 if isinstance(layer, AvgPool2D) else 2
                weights = bias = None
            else:
                raise ValueError("expected convolution, normalization or pooling before Flatten")
            self._ops.append(((channels, kh, kw, *stride, *pad, mode), weights, bias))

    def save(self, path):
        """Atomically save the initialized network and training state."""
        from _axon_checkpoint import save_cnn
        save_cnn(self, path)

    def predict(self, images):
        return self._forward(*_batch(images))

    def encode(self, images):
        """Return flattened spatial features before the first dense layer."""
        return self._forward(*_batch(images), encode=True)

    def _forward(self, shape, values, labels=None, lr=None, encode=False,
                 optimizer="sgd", weight_decay=0., reset=False):
        from axon import Dense, Sequential
        tape = []
        chw = shape[1:]
        if shape[1] != self._channels or (self._shape and chw != self._shape):
            raise ValueError("input channel or image shape mismatch")
        norms = self._norms.copy()
        masks = {}
        if labels is not None and self._rates:
            # Stage the stream until the entire minibatch succeeds.
            rng = Random(0)
            rng.setstate(self._drop_rng.getstate())
        for i, (config, weights, bias) in enumerate(self._ops):
            n, _, h, w = shape
            c, kh, kw, sh, sw, ph, pw, _ = config
            if labels is not None:
                tape.append((values, shape, config, weights, bias))
            if i in self._rates:
                if labels is not None:
                    rate = self._rates[i]
                    masks[i] = bytes(rng.random() >= rate for _ in range(n*c))
                    raw = _dropout2d(values, shape, masks[i], rate)
                    values = memoryview(raw).cast("d")
                continue
            if i in norms:
                state = norms[i]
                raw, mean, var = _batchnorm(values, shape, weights, bias, *state, labels is not None)
                norms[i] = (*state[:2], mean, var)
                values = memoryview(raw).cast("d")
                continue
            values = memoryview(_spatial(values, shape, config, weights, bias)).cast("d")
            shape = (n, c, 1+(h+2*ph-kh)//sh, 1+(w+2*pw-kw)//sw)
        width = prod(shape[1:])
        head = self._dense
        if head is None:
            layers = []
            size = width
            for layer in self._head:
                if isinstance(layer, Dense):
                    if layer.outputs is None:
                        layer = Dense(size, layer.inputs, layer.activation, layer.init)
                    if layer.inputs != size:
                        raise ValueError("dense input width mismatch")
                    size = layer.outputs
                layers.append(layer)
            head = Sequential(layers, seed=self._seed, loss=self._loss)
        rows = [values[i:i+width] for i in range(0, len(values), width)]
        if encode:
            result = [row.tolist() for row in rows]
        elif labels is None:
            result = head.predict(rows)
        else:
            result, dense_grad, signal = head._cnn_grad(rows, labels)
            # Compute all gradients using pre-update weights. Only commit
            # after every candidate parameter has passed finite checks.
            proposed = self._ops.copy()
            previous = self._adaptive
            if reset or previous is None or previous[0] != optimizer:
                step, states = 0, [None] * (len(tape)+1)
            else:
                _, step, states = previous
            updated = [None] * len(states)
            for i in reversed(range(len(tape))):
                inputs, dims, config, weights, bias = tape[i]
                if i in masks:
                    raw = _dropout2d(signal, dims, masks[i], self._rates[i])
                    signal = memoryview(raw).cast("d")
                    continue
                if i in norms:
                    raw, dw, db = _batchnorm(inputs, dims, weights, bias,
                                             *self._norms[i], True, signal)
                    signal = memoryview(raw).cast("d")
                else:
                    signal, dw, db = _spatial(inputs, dims, config, weights, bias, signal)
                if weights is None:
                    continue
                if optimizer == "sgd":
                    proposed[i] = (config, _step(weights, dw, lr), _step(bias, db, lr))
                else:
                    params, updated[i] = head._cnn_adam(
                        weights+bias, dw+db, states[i], step, lr, weight_decay)
                    proposed[i] = config, params[:len(weights)], params[len(weights):]
            if optimizer == "sgd":
                head._cnn_sgd(dense_grad, lr)
                self._adaptive = None
            else:
                updated[-1] = head._cnn_adam(None, dense_grad, states[-1], step, lr, weight_decay)
                self._adaptive = optimizer, step+1, updated
            self._ops = proposed
            self._norms = norms
            if masks:
                self._drop_rng = rng
        self._shape, self._dense = chw, head
        return result

    def train(self, X, y, *, epochs=1, lr=0.01, batch=32, shuffle=True, verbose=False,
              optimizer="sgd", weight_decay=0., reset=False):
        """Return the final epoch's sample-weighted mean pre-update loss."""
        from axon import Dropout
        if any(isinstance(layer, Dropout) and layer.rate for layer in self._head):
            raise ValueError("use Dropout2D before Flatten instead of dense dropout")
        if any(type(v) is not int or v < 1 for v in (epochs, batch)):
            raise ValueError("epochs and batch must be positive integers")
        if type(lr) not in (int, float) or not isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
        if optimizer not in ("sgd", "adam", "adamw") or type(reset) is not bool:
            raise ValueError("expected sgd, adam or adamw and a boolean reset")
        if (type(weight_decay) not in (int, float) or not isfinite(weight_decay)
                or weight_decay < 0 or (weight_decay and optimizer != "adamw")):
            raise ValueError("nonnegative weight decay requires adamw")
        n = len(X)
        if not n or len(y) != n:
            raise ValueError("expected equally sized nonempty inputs and labels")
        labels = self._targets(y)
        for epoch in range(epochs):
            order = list(range(n))
            if shuffle:
                self._rng.shuffle(order)
            mean = 0.0
            for start in range(0, n, batch):
                ids = order[start:start+batch]
                shape, values = _batch([X[i] for i in ids])
                loss = self._forward(shape, values, [labels[i] for i in ids], lr,
                                     optimizer=optimizer, weight_decay=weight_decay, reset=reset)
                reset = False
                mean += loss * (len(ids) / n)
            self.loss_history.append(mean)
            if verbose:
                print(f"epoch {epoch+1}  loss {mean:.6f}")
        return mean

    def _targets(self, y):
        head = self._head[-1]
        width = head.outputs or head.inputs
        labels = []
        for v in y:
            if not hasattr(v, "__len__"):
                value = float(v)
                if head.activation == "softmax":
                    if not value.is_integer() or not 0 <= value < width:
                        raise ValueError("invalid class index")
                    labels.append(int(value))
                    continue
                row = [value]
            else:
                row = list(map(float, v))
            if len(row) != width or not all(map(isfinite, row)):
                raise ValueError("invalid target shape or value")
            if head.activation != "linear" and any(not 0 <= a <= 1 for a in row):
                raise ValueError("classification targets must be in [0, 1]")
            if head.activation == "softmax" and abs(sum(row)-1) > 1e-7:
                raise ValueError("class probabilities must sum to one")
            labels.append(row)
        return labels


def _step(params, gradients, lr):
    updated = [p-lr*g for p, g in zip(params, gradients, strict=True)]
    if not all(map(isfinite, updated)):
        raise FloatingPointError("nonfinite CNN update")
    return updated
