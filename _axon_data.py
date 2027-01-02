"""Standard-library data preparation and evaluation for the native ANN."""
import csv
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass

from ann import ANN, load as _native_load
import json
from pathlib import Path
import tempfile
import zipfile


def _number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("expected a finite number")
    return x


def _feature(value):
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "na", "nan", "?")):
        return None
    return _number(value)


class Dataset:
    """Raw numeric rows. Splitting and preprocessing happen during fit."""

    def __init__(self, X, y, *, test_size=.2, validation_size=.1, seed=42,
                 scale="standard", missing="mean"):
        if not (0 <= test_size and 0 <= validation_size and test_size + validation_size < 1):
            raise ValueError("split fractions must be nonnegative and sum to less than one")
        if scale not in ("standard", "minmax", None) or missing not in ("mean", "error"):
            raise ValueError("unsupported preprocessing policy")
        self.X = tuple(tuple(map(_feature, row)) for row in X)
        self.y = tuple(y)
        if not self.X or len(self.X) != len(self.y) or not self.X[0]:
            raise ValueError("expected matching nonempty features and targets")
        if any(len(row) != len(self.X[0]) for row in self.X):
            raise ValueError("inconsistent feature count")
        if any(v is None or (isinstance(v,str) and not v.strip()) or
               (isinstance(v,float) and not math.isfinite(v)) for v in self.y):
            raise ValueError("missing or nonfinite target")
        if missing == "error" and any(None in row for row in self.X):
            raise ValueError("missing feature")
        self.test_size, self.validation_size = test_size, validation_size
        self.seed, self.scale, self.missing = seed, scale, missing

    @classmethod
    def from_csv(cls, path, target, **options):
        with open(path, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = [v.strip() for v in next(reader, [])]
            if target not in header or len(set(header)) != len(header) or "" in header:
                raise ValueError("expected unique headers including the target")
            index = header.index(target)
            X, y = [], []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"wrong field count at line {reader.line_num}")
                y.append(row.pop(index).strip())
                X.append(row)
        return cls(X, y, **options)

    def split(self, *, stratify=False):
        """Return disjoint row indices. Keep at least one training row per group."""
        groups = defaultdict(list)
        for i, label in enumerate(self.y):
            groups[label if stratify else None].append(i)
        rng = random.Random(self.seed)
        parts = {"train": [], "validation": [], "test": []}
        for ids in groups.values():
            rng.shuffle(ids)
            n = len(ids)
            t = min(n-1, round(n*self.test_size))
            v = min(n-t-1, round(n*self.validation_size))
            parts["test"].extend(ids[:t])
            parts["validation"].extend(ids[t:t+v])
            parts["train"].extend(ids[t+v:])
        training = set(parts["train"])
        # Small groups can all round down. Reserve a holdout when feasible.
        for key, fraction in (("test", self.test_size), ("validation", self.validation_size)):
            if fraction and not parts[key]:
                for ids in groups.values():
                    candidates = [i for i in ids if i in training]
                    if len(candidates) > 1:
                        parts["train"].remove(candidates[0])
                        training.remove(candidates[0])
                        parts[key].append(candidates[0])
                        break
        for ids in parts.values():
            rng.shuffle(ids)
        return parts


@dataclass(frozen=True)
class _Column:
    mean: float
    offset: float
    divisor: float

    @classmethod
    def fit(cls, values, scale):
        observed = [v for v in values if v is not None]
        if not observed:
            raise ValueError("feature has no observations in training data")
        mean = statistics.mean(observed)
        if scale == "standard":
            filled = [mean if v is None else v for v in values]
            return cls(mean, mean, statistics.pstdev(filled) or 1)
        if scale == "minmax":
            return cls(mean, min(observed), max(observed)-min(observed) or 1)
        return cls(mean, 0, 1)


def _validation_loss(task, predictions, targets):
    if task == "regression":
        return _number(statistics.fmean((p-y)**2 for p, y in zip(predictions, targets)))
    def probability(p, y):
        if task == "multiclass":
            return p[y]
        return p if y else 1-p
    return statistics.fmean(-math.log(max(probability(p, y), 1e-15))
                            for p, y in zip(predictions, targets))


def _monitor(net, X, y, vx, vy, task, patience, delta, callbacks, options):
    from contextlib import nullcontext
    epochs = options.pop("epochs", 1000)
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    verbose = options.pop("verbose", False)
    records = []
    best = reference = math.inf
    best_epoch = None
    stale = 0
    with (tempfile.TemporaryDirectory() if patience else nullcontext()) as folder:
        for epoch in range(1, epochs+1):
            loss = net.train(X, y, epochs=1, **options)
            options.pop("reset", None)
            val = _validation_loss(task, net.predict(vx), vy) if vx else None
            record = dict(epoch=epoch, loss=loss, val_loss=val)
            records.append(record)
            if val is not None and val < best:
                best, best_epoch, best_loss = val, epoch, loss
                if patience:
                    checkpoint = Path(folder) / "best.bin"
                    net.save(checkpoint)
            if verbose:
                print(f"epoch {epoch}  loss {loss:.6f}")
            for callback in callbacks:
                callback(record.copy())
            if patience:
                if val < reference - delta:
                    reference, stale = val, 0
                else:
                    stale += 1
                if stale >= patience:
                    break
        if patience:
            net, loss = _native_load(checkpoint), best_loss
    return net, loss, records, best_epoch


class _Estimator:
    def __init__(self, layers=(32,), *, activation="tanh", seed=42):
        self.layers, self.activation, self.seed = tuple(layers), activation, seed
        self._net = None
        self.history_ = []
        self.best_epoch_ = None

    @staticmethod
    def _transform(X, columns, missing):
        result = []
        for row in X:
            values = tuple(map(_feature, row))
            if len(values) != len(columns):
                raise ValueError("incorrect input width")
            if missing == "error" and None in values:
                raise ValueError("missing feature")
            result.append([((c.mean if v is None else v)-c.offset)/c.divisor
                           for c, v in zip(columns, values)])
        return result

    def summary(self):
        """Return the fitted network layout and trainable parameter count."""
        self._check()
        widths, task = self._net._layout()
        return dict(task=task, widths=widths,
                    parameters=sum((a+1)*b for a, b in zip(widths, widths[1:])))

    def fit(self, data, *, history=False, patience=None, min_delta=0.,
            callbacks=(), **training):
        """Fit a fresh estimator, optionally monitoring validation loss."""
        callbacks = tuple(callbacks)
        if any(not callable(cb) for cb in callbacks):
            raise TypeError("callbacks must be callable")
        if patience is not None and (type(patience) is not int or patience < 1):
            raise ValueError("patience must be a positive integer")
        min_delta = _number(min_delta)
        if min_delta < 0 or (min_delta and patience is None):
            raise ValueError("min_delta requires patience and must be nonnegative")
        parts = data.split(stratify=self._classification)
        train = parts["train"]
        rows = [data.X[i] for i in train]
        columns = tuple(_Column.fit(col, data.scale) for col in zip(*rows))
        X = self._transform(rows, columns, data.missing)
        labels = [data.y[i] for i in train]
        if self._classification:
            classes = tuple(dict.fromkeys(labels))
            if len(classes) < 2:
                raise ValueError("classification requires two or more classes")
            codes = {label:i for i,label in enumerate(classes)}
            y = [codes[label] for label in labels]
            task = "binary" if len(classes) == 2 else "multiclass"
            width = 1 if task == "binary" else len(classes)
        else:
            classes, task, width = (), "regression", 1
            targets = list(map(_number, data.y))
            y = [targets[i] for i in train]
        net = ANN([len(columns), *self.layers, width], activation=self.activation,
                  task=task, seed=self.seed)
        records, best_epoch = [], None
        if history or callbacks or patience is not None:
            ids = parts["validation"]
            if patience is not None and not ids:
                raise ValueError("early stopping requires validation rows")
            vx = self._transform([data.X[i] for i in ids], columns, data.missing)
            vy = [codes[data.y[i]] if classes else targets[i] for i in ids]
            net, loss, records, best_epoch = _monitor(
                net, X, y, vx, vy, task, patience, min_delta, callbacks, training)
        else:
            loss = net.train(X, y, **training)
        self.history_, self.best_epoch_ = records, best_epoch
        self._net, self._columns, self._data = net, columns, data
        self._missing = data.missing
        self.classes_, self.loss_, self.splits_ = classes, loss, parts
        return self

    def _check(self):
        if self._net is None:
            raise RuntimeError("call fit first")

    def _outputs(self, X):
        self._check()
        return self._net.predict(self._transform(X, self._columns, self._missing))

    def score_data(self, X, y):
        """Evaluate explicit labeled rows using the original training transform."""
        actual = list(y)
        predicted = self.predict(X)
        if len(actual) != len(predicted):
            raise ValueError("feature and target lengths differ")
        if self._classification and not set(actual).issubset(self.classes_):
            raise ValueError("unknown class label")
        return self._metrics(actual, predicted)

    def save(self, path):
        self._check()
        if any(type(c) not in (str, int, float, bool) for c in self.classes_):
            raise TypeError("checkpoint labels must be plain strings or numbers")
        metadata = dict(version=1, classes=self.classes_, missing=self._missing,
                        columns=[[c.mean,c.offset,c.divisor] for c in self._columns],
                        layers=self.layers, activation=self.activation, seed=self.seed,
                        loss=self.loss_)
        raw = json.dumps(metadata, allow_nan=False)
        dest = Path(path)
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            native = Path(folder)/"network.bin"
            archive = Path(folder)/"model.zip"
            self._net.save(native)
            with zipfile.ZipFile(archive, "w") as z:
                z.write(native, "network.bin")
                z.writestr("metadata.json", raw)
            archive.replace(dest)

    def evaluate(self, split="test"):
        self._check()
        if self._data is None:
            raise ValueError("loaded estimators have no stored dataset; use score_data(X, y)")
        ids = self.splits_.get(split)
        if not ids:
            raise ValueError("unknown or empty split; adjust fractions or supply more rows")
        return self._metrics([self._data.y[i] for i in ids],
                             self.predict([self._data.X[i] for i in ids]))


class Classifier(_Estimator):
    _classification = True

    def predict_proba(self, X):
        raw = self._outputs(X)
        return [[1-p,p] for p in raw] if len(self.classes_) == 2 else raw

    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=p.__getitem__)]
                for p in self.predict_proba(X)]

    def _metrics(self, actual, predicted):
        codes = {label:i for i,label in enumerate(self.classes_)}
        n = len(codes)
        cm = [[0]*n for _ in range(n)]
        for a,p in zip(actual,predicted):
            cm[codes[a]][codes[p]] += 1
        precision = recall = f1 = correct = 0
        for i in range(n):
            tp = cm[i][i]
            support, calls = sum(cm[i]), sum(row[i] for row in cm)
            correct += tp
            precision += tp/(calls or 1)
            recall += tp/(support or 1)
            f1 += 2*tp/((support+calls) or 1)
        return dict(accuracy=correct/len(actual), precision=precision/n,
                    recall=recall/n, f1=f1/n, confusion_matrix=cm, labels=self.classes_)


class Regressor(_Estimator):
    _classification = False
    predict = _Estimator._outputs

    def _metrics(self, actual, predicted):
        y = list(map(_number, actual))
        errors = [a-p for a,p in zip(y,predicted)]
        mse = statistics.mean(e*e for e in errors)
        variance = statistics.pvariance(y)
        return dict(mse=mse, mae=statistics.mean(map(abs,errors)),
                    rmse=math.sqrt(mse), r2=1-mse/variance if variance else None)


def load(path):
    """Load an estimator archive or a legacy native model."""
    with open(path, "rb") as stream:
        if stream.read(2) != b"PK":
            return _native_load(path)
    try:
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) in (["cnn.json", "network.bin"],
                                        ["cnn.json", "moments.bin", "network.bin"]):
                from _axon_checkpoint import load_cnn
                return load_cnn(z)
            if sorted(z.namelist()) != ["metadata.json", "network.bin"]:
                raise ValueError("invalid estimator archive")
            if any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()):
                raise ValueError("expected uncompressed entries")
            meta = json.loads(z.read("metadata.json"))
            if meta["version"] != 1 or meta["missing"] not in ("mean", "error"):
                raise ValueError("unknown estimator format")
            if not isinstance(meta["classes"], list) or not isinstance(meta["layers"], list):
                raise ValueError("invalid layer or class metadata")
            labels = tuple(meta["classes"])
            if any(type(c) not in (str,int,float,bool) or
                   (type(c) is float and not math.isfinite(c)) for c in labels):
                raise ValueError("invalid class label")
            if meta["activation"] not in ("relu","sigmoid","tanh") or any(
                    type(n) is not int or n < 1 for n in meta["layers"]):
                raise ValueError("invalid hidden layer metadata")
            if len(labels)==1 or len(set(labels))!=len(labels):
                raise ValueError("invalid class labels")
            columns = tuple(_Column(*map(_number, row)) for row in meta["columns"])
            if not columns or any(c.divisor <= 0 for c in columns):
                raise ValueError("invalid scaling parameters")
            cls = Classifier if labels else Regressor
            model = cls(meta["layers"],activation=meta["activation"],seed=meta["seed"])
            with tempfile.TemporaryDirectory() as folder:
                native = Path(folder)/"network.bin"
                with z.open("network.bin") as src, native.open("wb") as dst:
                    while chunk := src.read(1024*1024):
                        dst.write(chunk)
                model._net = _native_load(native)
            model._data, model.splits_ = None, {}
            model.classes_, model.loss_ = labels, _number(meta["loss"])
            model._columns, model._missing = columns, meta["missing"]
            width = len(labels) if len(labels)>2 else 1
            task = "multiclass" if width>1 else "binary" if labels else "regression"
            if model._net._layout() != ((len(columns), *model.layers, width), task):
                raise ValueError("checkpoint topology or task mismatch")
            if model._net._estimator_activation() != model.activation:
                raise ValueError("checkpoint activation mismatch")
            return model
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid estimator archive") from exc
