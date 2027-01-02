"""NCHW model declarations and inference using AXON's native kernels."""
from dataclasses import dataclass
from math import prod, sqrt
from random import Random
from ann import _spatial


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
        if depth == 4:
            flat.append(float(node))
            return
        if isinstance(node, (str, bytes)) or not len(node):
            raise ValueError("expected nonempty NCHW data")
        if len(shape) == depth:
            shape.append(len(node))
            if prod(shape) > 50_000_000:
                raise ValueError("batch too large")
        if len(node) != shape[depth]:
            raise ValueError("ragged NCHW batch")
        for child in node:
            visit(child, depth+1)

    try:
        visit(images, 0)
    except TypeError as exc:
        raise ValueError("expected a numeric NCHW batch") from exc
    return tuple(shape), flat


class CNN:
    """Inference model. First successful prediction fixes the CHW dimensions."""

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
            elif isinstance(layer, MaxPool2D):
                kh, kw = _pair(layer.kernel_size)
                stride = (kh, kw) if layer.stride is None else _pair(layer.stride)
                pad = (0, 0)
                mode = 3 if isinstance(layer, AvgPool2D) else 2
                weights = bias = None
            else:
                raise ValueError("expected convolution or pooling before Flatten")
            self._ops.append(((channels, kh, kw, *stride, *pad, mode), weights, bias))

    def predict(self, images):
        from axon import Dense, Sequential
        shape, values = _batch(images)
        chw = shape[1:]
        if shape[1] != self._channels or (self._shape and chw != self._shape):
            raise ValueError("input channel or image shape mismatch")
        for config, weights, bias in self._ops:
            n, _, h, w = shape
            c, kh, kw, sh, sw, ph, pw, _ = config
            values = _spatial(values, shape, config, weights, bias)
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
        result = head.predict([values[i:i+width] for i in range(0, len(values), width)])
        self._shape, self._dense = chw, head
        return result
