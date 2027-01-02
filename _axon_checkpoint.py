"""Versioned CNN archives. No executable object serialization."""
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED

import ann
from _axon_cnn import CNN, Conv2D, BatchNorm2D, Dropout2D, MaxPool2D, AvgPool2D, Flatten


def save_cnn(model, path):
    from axon import Dropout
    if any(isinstance(layer, Dropout) and layer.rate for layer in model._head):
        raise ValueError("CNN checkpoints do not support dense-head dropout")
    if model._dense is None:
        raise ValueError("initialize the CNN before saving")
    path = Path(path)
    meta = dict(version=1, shape=model._shape, ops=model._ops, norms=model._norms,
                history=model.loss_history, rng=model._rng.getstate())
    if model._rates:
        meta.update(rates=model._rates, drop_rng=model._drop_rng.getstate())
    with TemporaryDirectory(dir=path.parent) as folder:
        native = Path(folder)/"network.bin"
        archive = Path(folder)/"checkpoint"
        model._dense.save(native)
        with ZipFile(archive, "w") as z:
            if model._adaptive is not None:
                kind, step, blocks = model._adaptive
                meta.update(version=2, optimizer=kind, step=step, byteorder=sys.byteorder)
                with z.open("moments.bin", "w") as stream:
                    for block in blocks:
                        if block is not None:
                            stream.write(block)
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
    if meta["version"] != (2 if "moments.bin" in z.namelist() else 1) or len(shape) != 3 or any(
            type(v) is not int or v < 1 for v in shape):
        raise ValueError("invalid CNN version or shape")
    channels, h, w = shape
    layers, ops, norms = [], [], {}
    rates = meta.get("rates", {})
    if not isinstance(rates, dict):
        raise ValueError("invalid dropout metadata")
    states = meta.get("norms", {})
    if not isinstance(states, dict):
        raise ValueError("invalid normalization state")
    for config, weights, bias in meta["ops"]:
        o, kh, kw, sh, sw, ph, pw, mode = config
        if any(type(v) is not int for v in config) or mode not in range(6):
            raise ValueError("invalid spatial operation")
        if mode == 5:
            layer = Dropout2D(rates.pop(str(len(ops))))
            if (not layer.rate or config != [channels,1,1,1,1,0,0,5]
                    or weights is not None or bias is not None):
                raise ValueError("invalid dropout operation")
        elif mode == 4:
            if config != [channels,1,1,1,1,0,0,4]:
                raise ValueError("invalid normalization geometry")
            eps, momentum, mean, var = states.pop(str(len(ops)))
            layer = BatchNorm2D(channels, eps, momentum)
            for vector in (weights, bias, mean, var):
                _numbers(vector, channels)
            if min(var) < 0:
                raise ValueError("negative running variance")
            norms[len(ops)] = (eps, momentum, mean, var)
        elif mode < 2:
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
    if rates:
        raise ValueError("orphan dropout state")
    if states:
        raise ValueError("orphan normalization state")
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
    if model._rates:
        version, state, gaussian = meta["drop_rng"]
        if version != 3 or gaussian is not None:
            raise ValueError("invalid dropout RNG state")
        model._drop_rng.setstate((version, tuple(state), None))
    model._norms = norms
    model._shape, model._ops, model._dense = shape, ops, head
    history = meta["history"]
    _numbers(history, len(history))
    model.loss_history = history
    version, state, gaussian = meta["rng"]
    if version != 3 or gaussian is not None:
        raise ValueError("invalid shuffle state")
    model._rng.setstate((version, tuple(state), None))
    if meta["version"] == 2:
        kind, step = meta["optimizer"], meta["step"]
        if (kind not in ("adam", "adamw") or type(step) is not int or
                not 0 < step < 2**63-1 or meta["byteorder"] != sys.byteorder):
            raise ValueError("invalid CNN optimizer state")
        counts = [len(w)+len(b) if w is not None else 0 for _, w, b in ops]
        counts.append(head.parameter_count())
        if z.getinfo("moments.bin").file_size != 16*sum(counts):
            raise ValueError("invalid CNN optimizer size")
        blocks = []
        with z.open("moments.bin") as stream:
            for count in counts:
                if not count:
                    blocks.append(None)
                    continue
                raw = stream.read(16*count)
                values = memoryview(raw).cast("d")
                if (len(values) != 2*count or not all(map(math.isfinite, values))
                        or min(values[count:]) < 0):
                    raise ValueError("invalid CNN moments")
                blocks.append(raw)
        model._adaptive = kind, step, blocks
    return model
