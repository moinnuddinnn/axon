"""Python declarations for AXON's native dense networks."""
from dataclasses import dataclass
from ann import ANN

__all__ = ["ANN", "load", "Sequential", "Dense", "Dropout"]


@dataclass(frozen=True)
class Dense:
    inputs: int
    outputs: int
    activation: str = "linear"
    init: str = "auto"

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.inputs, self.outputs)):
            raise ValueError("widths must be positive integers")
        if self.init not in ("auto", "he_uniform", "xavier_uniform"):
            raise ValueError("unknown initializer")


@dataclass(frozen=True)
class Dropout:
    rate: float

    def __post_init__(self):
        if not 0 <= self.rate < 1:
            raise ValueError("dropout must be in [0, 1)")


def Sequential(layers, *, seed=42, loss=None):
    """Compile dense and dropout declarations into a native ANN."""
    layers = tuple(layers)
    if not layers or not isinstance(layers[-1], Dense):
        raise ValueError("end the network with a Dense layer")
    heads = {"linear": ("regression", "mse"),
             "softmax": ("multiclass", "cross_entropy"),
             "sigmoid": ("binary", "binary_cross_entropy")}
    head = layers[-1].activation
    if head not in heads:
        raise ValueError("output activation must be linear, softmax or sigmoid")
    task, expected = heads[head]
    if loss is not None and loss != expected:
        raise ValueError(f"{head} requires {expected}")
    widths, config = [], []
    for i, layer in enumerate(layers):
        if isinstance(layer, Dropout):
            if not i or not isinstance(layers[i-1], Dense):
                raise ValueError("dropout must follow a hidden Dense layer")
            act, _, he = config[-1]
            config[-1] = (act, float(layer.rate), he)
            continue
        if not isinstance(layer, Dense):
            raise TypeError("expected Dense or Dropout")
        if not widths:
            widths.append(layer.inputs)
        if widths[-1] != layer.inputs:
            raise ValueError(f"layer {i} expects {layer.inputs} inputs, received {widths[-1]}")
        widths.append(layer.outputs)
        # The native task determines the final activation.
        act = 0 if i == len(layers)-1 else ("tanh", "relu", "sigmoid").index(layer.activation)
        he = layer.init == "he_uniform" or (layer.init == "auto" and layer.activation == "relu")
        config.append((act, 0.0, int(he)))
    return ANN(widths, task=task, seed=seed, _config=tuple(config))

from _axon_data import Dataset, Classifier, Regressor, load

__all__ += ["Dataset", "Classifier", "Regressor"]

from _axon_replay import ReplayMemory, ReplaySample

__all__ += ["ReplayMemory", "ReplaySample"]
