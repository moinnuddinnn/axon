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
    score: float | None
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
                raise ValueError("candidates requires interference or hybrid")
            return self.search(row, k)
        if strategy not in ("interference", "hybrid"):
            raise ValueError("strategy must be similarity, interference or hybrid")
        if candidates is None:
            candidates = min(4 * k, 1000)
        if type(candidates) is not int or not k <= candidates <= 1000:
            raise ValueError("expected k <= candidates <= 1000")
        samples = self.search(row, candidates)
        if strategy == "hybrid":
            ranked = _rank_conflicts(self.model, [row], [label], samples, len(samples))
            return _diversify(self.model, ranked, k)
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


def _diversify(model, ranked, k):
    """Greedy equal-weight conflict, nearest-selected distance and class coverage."""
    if not ranked:
        return []
    vectors = []
    for key in model.encode([s.features for s in ranked]):
        norm = math.hypot(*key)
        if not norm or not math.isfinite(norm):
            raise ValueError("hybrid selection requires finite nonzero embeddings")
        vectors.append([v/norm for v in key])
    remaining = list(range(len(ranked)))
    distances = [1.0] * len(ranked)
    counts = {}
    chosen = []

    def score(i):
        sample = ranked[i]
        conflict = (1 - (sample.gradient_cosine or 0.0)) / 2
        coverage = 1 / (1 + counts.get(sample.label, 0))
        return conflict + distances[i] + coverage

    while remaining and len(chosen) < k:
        best = max(remaining, key=score)
        remaining.remove(best)
        sample = ranked[best]
        chosen.append(sample)
        counts[sample.label] = counts.get(sample.label, 0) + 1
        if len(chosen) == k:
            break
        for i in remaining:
            cosine = math.fsum(a*b for a, b in zip(vectors[i], vectors[best], strict=True))
            distances[i] = min(distances[i], max(0., (1-cosine)/2))
    return chosen


class CNNReplayMemory:
    """Ket-backed latent replay. Only the dense head changes during replay."""

    def __init__(self, model, name, *, create=False, client=None):
        from _axon_cnn import CNN
        from axon import Dropout
        if not isinstance(model, CNN) or model._dense is None:
            raise ValueError("build the CNN with predict, encode or train first")
        if model._head[-1].activation != "softmax":
            raise ValueError("CNN replay requires a softmax head")
        if any(isinstance(l, Dropout) and l.rate for l in model._head):
            raise ValueError("replay does not support dense-head dropout")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", name):
            raise ValueError("invalid memory name")
        self.model = model
        widths, _ = model._dense._layout()
        self.width, self.classes = widths[0], widths[-1]
        self._identity = self._fingerprint()
        self.name = f"cnn1_{name}_{self._identity[:32]}"
        if client is None:
            from ket import Client
            client = Client()
        if create:
            self._collection = client.create_collection(self.name, self.width)
        elif self.name in client.list_collections():
            self._collection = client.collection(self.name)
        else:
            raise ValueError("no memory for this encoder")

    def _fingerprint(self):
        from array import array
        h = sha256(str((self.model._shape, self.classes)).encode())
        for i, (config, weights, bias) in enumerate(self.model._ops):
            if i in self.model._norms:
                eps, _, mean, var = self.model._norms[i]
                h.update(array("d", [eps, *mean, *var]))
            h.update(str(config).encode())
            if weights is not None:
                h.update(array("d", weights))
                h.update(array("d", bias))
        return h.hexdigest()

    def _encode(self, images):
        if self._fingerprint() != self._identity:
            raise ValueError("CNN encoder changed, rebuild memory")
        return self.model.encode(images)

    def _label(self, label):
        if type(label) is not int or not 0 <= label < self.classes:
            raise ValueError("invalid class index")
        return label

    def add(self, image, label):
        row = self._encode([image])[0]
        if not any(row):
            raise ValueError("cannot index a zero vector")
        return self._collection.insert(row, title=str(self._label(label)), tag=self._identity)

    def _get(self, index, score):
        record = self._collection.get(index)
        if (not record.live or record.tag != self._identity or
                len(record.vector) != self.width or not any(record.vector) or
                not all(type(x) in (float, int) and math.isfinite(x) for x in record.vector)):
            raise ValueError("invalid CNN memory record")
        return ReplaySample(index, tuple(record.vector), self._label(json.loads(record.title)), score)

    def _nearest(self, row, k):
        if type(k) is not int or not 1 <= k <= 1000 or not any(row):
            raise ValueError("expected nonzero query and k in 1..1000")
        return [self._get(hit.id, hit.score) for hit in self._collection.search(row, k=k)]

    def search(self, image, k=2):
        return self._nearest(self._encode([image])[0], k)

    def train_batch(self, images, labels, *, lr=0.01, k=1, ids=None):
        """Replay k neighbors per image, or explicit IDs. Use ids=[] for no replay."""
        if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("invalid learning rate")
        rows = self._encode(images)
        targets = [self._label(y) for y in labels]
        if len(targets) != len(rows):
            raise ValueError("label count mismatch")
        if ids is None:
            samples = [sample for row in rows for sample in self._nearest(row, k)]
        else:
            samples = [self._get(i, None) for i in ids]
        rows.extend(s.features for s in samples)
        targets.extend(s.label for s in samples)
        head = self.model._dense
        loss, g, _ = head._cnn_grad(rows, targets)
        head._cnn_sgd(g, lr)
        self.model._adaptive = None
        return loss, [s.id for s in samples]
