"""Local, append-only supervised replay with a frozen AXON encoder."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import re


@dataclass(frozen=True)
class ReplaySample:
    id: int
    features: tuple[float, ...]
    label: int
    score: float
    gradient_cosine: float | None = None


class ReplayMemory:
    """One Ket collection per namespace and frozen classifier feature space."""

    def __init__(self, model, name, *, create=False, client=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", name):
            raise ValueError("use a 1–24 character replay name")
        self.model = model
        self.shape, self.task = model._layout()
        if self.task not in ("multiclass", "binary"):
            raise ValueError("replay requires a binary or multiclass model")
        self._identity = self._fingerprint()
        self.name = f"ax1_{name}_{self._identity[:32]}"
        if client is None:
            from ket import Client
            client = Client()
        if create:
            self._collection = client.create_collection(self.name, self.shape[-2])
        else:
            if self.name not in client.list_collections():
                raise ValueError("no replay collection for this name and encoder")
            self._collection = client.collection(self.name)

    def _fingerprint(self):
        digest = sha256(str(self.model._layout()).encode())
        for chunk in self.model._encoder_state():
            digest.update(chunk)
        return digest.hexdigest()

    def _features(self, row):
        if not isinstance(row, (list, tuple)) or len(row) != self.shape[0]:
            raise ValueError("invalid replay input shape")
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in row):
            raise ValueError("expected finite numeric features")
        return tuple(map(float, row))

    def _label(self, label):
        classes = 2 if self.task == "binary" else self.shape[-1]
        if type(label) is not int or not 0 <= label < classes:
            raise ValueError("invalid class index")
        return label

    def _key(self, row):
        if self._fingerprint() != self._identity:
            raise ValueError("encoder changed, rebuild replay memory")
        key = self.model.encode([row])[0]
        if not any(key):
            raise ValueError("cosine retrieval requires a nonzero embedding")
        return key

    def add(self, features, label):
        row = self._features(features)
        payload = json.dumps([row, self._label(label)], allow_nan=False)
        return self._collection.insert(self._key(row), title=payload, tag=self._identity)

    def search(self, features, k=2):
        if type(k) is not int or not 1 <= k <= 1000:
            raise ValueError("k must be between 1 and 1000")
        hits = self._collection.search(self._key(self._features(features)), k=k)
        samples = []
        for hit in hits:
            record = self._collection.get(hit.id)
            if not record.live or record.tag != self._identity:
                raise ValueError("unexpected replay record")
            payload = json.loads(record.title)
            if not isinstance(payload, list) or len(payload) != 2:
                raise ValueError("invalid replay payload")
            samples.append(ReplaySample(hit.id, self._features(payload[0]),
                                        self._label(payload[1]), hit.score))
        return samples

    def select(self, features, label, *, k=2, strategy="similarity", candidates=None):
        """Rank without updating. Smaller gradient cosine means greater conflict."""
        row, label = self._features(features), self._label(label)
        if type(k) is not int or not 1 <= k <= 1000:
            raise ValueError("k must be between 1 and 1000")
        if strategy == "similarity":
            if candidates is not None:
                raise ValueError("candidates requires the interference strategy")
            return self.search(row, k)
        if strategy != "interference":
            raise ValueError("strategy must be similarity or interference")
        if candidates is None:
            candidates = min(4 * k, 1000)
        if type(candidates) is not int or not k <= candidates <= 1000:
            raise ValueError("expected k <= candidates <= 1000")
        samples = self.search(row, candidates)
        return _rank_conflicts(self.model, [row], [label], samples, k)

    def train_step(self, features, label, *, k=2, strategy="similarity",
                   candidates=None, **options):
        """Retrieve before updating. The caller explicitly decides what to retain."""
        row, label = self._features(features), self._label(label)
        samples = self.select(row, label, k=k, strategy=strategy, candidates=candidates)
        loss = self.model.train_batch([row] + [s.features for s in samples],
                                      [label] + [s.label for s in samples], **options)
        return loss, samples


def _rank_conflicts(model, rows, labels, samples, k):
    # The caller verified all hidden layers are frozen. The output weights
    # and biases are the final contiguous block in AXON parameter order.
    width = model.trainable_parameter_count()
    if not width:
        raise ValueError("interference requires a trainable output layer")
    return _rank_suffix(model, rows, labels, samples, k, width)


def _rank_suffix(model, rows, labels, samples, k, width):
    """Compare a fixed parameter suffix even during encoder ablation."""
    if not samples:
        return []

    def direction(xs, ys):
        gradient = model.gradients(xs, ys)[-width:]
        norm = math.hypot(*gradient)
        if not math.isfinite(norm):
            raise ArithmeticError("nonfinite output gradient norm")
        return [v / norm for v in gradient] if norm else None

    current = direction(rows, labels)
    if current is None:
        return samples[:k]
    ranked = []
    for sample in samples:
        old = direction([sample.features], [sample.label])
        cosine = None
        if old is not None:
            dot = math.fsum(a * b for a, b in zip(current, old))
            cosine = max(-1.0, min(1.0, dot))
        ranked.append(replace(sample, gradient_cosine=cosine))
    # Stable sort preserves Ket order for ties. Undefined directions go last.
    ranked.sort(key=lambda s: s.gradient_cosine if s.gradient_cosine is not None else math.inf)
    return ranked[:k]
