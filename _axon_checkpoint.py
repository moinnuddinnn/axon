"""Versioned CNN archives. No executable object serialization."""
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED

import ann
from _axon_cnn import CNN, Conv2D, MaxPool2D, AvgPool2D, Flatten


def save_cnn(model, path):
    from axon import Dropout
    if any(isinstance(layer, Dropout) and layer.rate for layer in model._head):
        raise ValueError("CNN checkpoints do not support dropout")
    if model._dense is None:
        raise ValueError("initialize the CNN before saving")
    path = Path(path)
    meta = dict(version=1, shape=model._shape, ops=model._ops,
                history=model.loss_history, rng=model._rng.getstate())
    with TemporaryDirectory(dir=path.parent) as folder:
        native = Path(folder)/"network.bin"
        archive = Path(folder)/"checkpoint"
        model._dense.save(native)
        with ZipFile(archive, "w") as z:
            z.writestr("cnn.json", json.dumps(meta, allow_nan=False, separators=(",", ":")))
            z.write(native, "network.bin")
        os.replace(archive, path)


def _numbers(values, n):
    if not isinstance(values, list) or len(values) != n or not all(
            type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("invalid CNN parameter vector")


def load_cnn(z):
    from axon import Dense
    if any(i.compress_type != ZIP_STORED for i in z.infolist()):
        raise ValueError("expected uncompressed CNN archive")
    meta = json.loads(z.read("cnn.json"))
    shape = tuple(meta["shape"])
    if meta["version"] != 1 or len(shape) != 3 or any(
            type(v) is not int or v < 1 for v in shape):
        raise ValueError("invalid CNN version or shape")
    channels, h, w = shape
    layers, ops = [], []
    for config, weights, bias in meta["ops"]:
        o, kh, kw, sh, sw, ph, pw, mode = config
        if any(type(v) is not int for v in config) or mode not in range(4):
            raise ValueError("invalid spatial operation")
        if mode < 2:
            layer = Conv2D(channels, o, (kh, kw), (sh, sw), (ph, pw),
                           "relu" if mode else "linear")
            _numbers(weights, o*channels*kh*kw)
            _numbers(bias, o)
        else:
            if o != channels or ph or pw or weights is not None or bias is not None:
                raise ValueError("invalid pooling state")
            layer = (MaxPool2D if mode == 2 else AvgPool2D)((kh, kw), (sh, sw))
        layers.append(layer)
        ops.append((tuple(config), weights, bias))
        channels, h, w = o, 1+(h+2*ph-kh)//sh, 1+(w+2*pw-kw)//sw
        if min(h, w) < 1 or channels*h*w > 50_000_000:
            raise ValueError("invalid CNN geometry")
    if not layers or not isinstance(layers[0], Conv2D):
        raise ValueError("expected convolution first")
    with TemporaryDirectory() as folder:
        native = Path(folder)/"network.bin"
        native.write_bytes(z.read("network.bin"))
        head = ann.load(native)
    widths, task = head._layout()
    if widths[0] != channels*h*w or head.frozen_layers():
        raise ValueError("incompatible CNN head")
    activation = {"binary":"sigmoid", "multiclass":"softmax", "regression":"linear"}[task]
    layers.extend([Flatten(), Dense(widths[-1], activation=activation)])
    model = CNN(layers, 0, None)
    model._shape, model._ops, model._dense = shape, ops, head
    history = meta["history"]
    _numbers(history, len(history))
    model.loss_history = history
    version, state, gaussian = meta["rng"]
    if version != 3 or gaussian is not None:
        raise ValueError("invalid shuffle state")
    model._rng.setstate((version, tuple(state), None))
    return model
