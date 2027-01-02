import unittest
import axon


class NetworkTests(unittest.TestCase):
    def test_mse(self):
        model = axon.ANN([1, 3], task="regression")
        self.assertAlmostEqual(model.train([[0]], [[1, 1, 1]], epochs=1), 1)

    def test_rate(self):
        model = axon.ANN([1, 1])
        for rate in (float("inf"), float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                model.train([[0]], [1], lr=rate)

    def test_targets(self):
        for task, width, target in [("binary", 1, 2), ("multiclass", 2, [0, 0]),
                                    ("multiclass", 2, [-1, 2])]:
            with self.assertRaises(ValueError):
                axon.ANN([1, width], task=task).train([[0]], [target])

    def test_width(self):
        for task, width in [("binary", 2), ("multiclass", 1)]:
            with self.assertRaises(ValueError):
                axon.ANN([1, width], task=task)

    def test_unresolved_task(self):
        with self.assertRaises(RuntimeError):
            axon.ANN([1, 1]).predict([[0]])

    def test_invalid_checkpoint(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.bin"
            axon.ANN([1, 1]).save(path)
            valid = path.read_bytes()
            for damaged in (valid[:-1], valid + b"x"):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    axon.load(path)

    def test_overflow(self):
        model = axon.ANN([1, 1], task="regression")
        with self.assertRaises(FloatingPointError):
            model.train([[0]], [1e300], epochs=1)
        self.assertEqual(model.predict([[0]]), [0.0])


class SequentialTests(unittest.TestCase):
    def test_dropout(self):
        import tempfile
        from pathlib import Path
        X = [[0,0],[0,1],[1,0],[1,1]]
        y = [0,1,1,0]

        def make(rate):
            return axon.Sequential([
                axon.Dense(2,16,"relu"), axon.Dropout(rate),
                axon.Dense(16,8,"tanh"), axon.Dense(8,1,"sigmoid")],
                loss="binary_cross_entropy")

        a, b, plain = make(.2), make(.2), make(0)
        self.assertEqual(a.predict(X), plain.predict(X))
        for model in (a,b,plain):
            model.train(X,y,epochs=500,batch=3)
        pred = a.predict(X)
        self.assertEqual(pred, b.predict(X))
        self.assertNotEqual(pred, plain.predict(X))
        self.assertEqual([round(p) for p in pred], y)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.bin"
            a.save(path)
            self.assertEqual(axon.load(path).predict(X), pred)

    def test_heads(self):
        for head, width, y in [("linear",1,[1.2]), ("softmax",3,[2])]:
            net = axon.Sequential([axon.Dense(2,3,"sigmoid"),
                                   axon.Dense(3,width,head)])
            self.assertGreaterEqual(net.train([[1,0]],y,epochs=2), 0)

    def test_configuration(self):
        D = axon.Dense
        for layers in ([], [axon.Dropout(.2), D(2,1)], [D(2,3,"relu"), D(2,1)],
                       [D(2,3,"relu"),axon.Dropout(.5)], [D(2,1,"softmax")]):
            with self.assertRaises(ValueError):
                axon.Sequential(layers)
        with self.assertRaises(ValueError):
            axon.Sequential([D(2,1)], loss="cross_entropy")
        with self.assertRaises(ValueError):
            axon.Dropout(1)

    def test_initializers(self):
        def pred(init):
            return axon.Sequential([axon.Dense(2,1,init=init)]).predict([[1,1]])
        self.assertEqual(pred("auto"),pred("xavier_uniform"))
        self.assertNotEqual(pred("he_uniform"),pred("xavier_uniform"))


class OptimizerTests(unittest.TestCase):
    def test_resume(self):
        import tempfile
        from pathlib import Path
        X, y = [[0,0],[1,0],[0,1],[1,1]], [0,1,1,0]

        def make():
            return axon.Sequential([axon.Dense(2,8,"tanh"), axon.Dropout(.25),
                                    axon.Dense(8,1,"sigmoid")])

        for name in ("sgd","momentum","nesterov","adagrad","rmsprop","adam","adamw"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                args = dict(optimizer=name, batch=3, lr=.02, decay=.03, clip_norm=.4)
                full, split = make(), make()
                loss = full.train(X,y,epochs=9,**args)
                split.train(X,y,epochs=4,**args)
                path = Path(folder)/"net.bin"
                split.save(path)
                for net in (split, axon.load(path)):
                    self.assertEqual(net.train(X,y,epochs=5),loss)
                    self.assertEqual(net.predict(X),full.predict(X))
                path.write_bytes(path.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    axon.load(path)

    def test_first_update(self):
        # Zero input isolates the initially zero bias; MSE gradient is -2.
        for name, direction in {"sgd":2, "momentum":2, "nesterov":3.8,
                                "adagrad":2/(2+1e-8), "rmsprop":2/(.2+1e-8),
                                "adam":2/(2+1e-8), "adamw":2/(2+1e-8)}.items():
            net = axon.ANN([1,1],task="regression")
            net.train([[0]],[1],epochs=1,optimizer=name,lr=.1)
            self.assertAlmostEqual(net.predict([[0]])[0],.1*direction,places=12)

    def test_schedule_clip_and_reset(self):
        net = axon.ANN([1,1],task="regression")
        net.train([[0]],[10],epochs=2,optimizer="sgd",lr=.1,clip_norm=1,decay=1)
        self.assertAlmostEqual(net.predict([[0]])[0],.15)
        net.train([[0]],[10],epochs=1,reset=True)
        self.assertAlmostEqual(net.predict([[0]])[0],.25)

    def test_bad_settings(self):
        net = axon.ANN([1,1],task="regression")
        for args in (dict(optimizer="bad"),dict(decay=-1),dict(clip_norm=float("nan")),
                     dict(weight_decay=.1),dict(optimizer="adamw", weight_decay=-1)):
            with self.assertRaises(ValueError):
                net.train([[0]],[1],epochs=1,**args)


class DataTests(unittest.TestCase):
    def test_csv(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"sample.csv"
            path.write_text("x,label,y\n" + "".join(
                f'{i},"group,{i}",?\n{i},"group,{i}",{i}\n'*10 for i in range(3)))
            data = axon.Dataset.from_csv(path, target="label")
            m = axon.Classifier([8]).fit(data,epochs=200)
            self.assertEqual(m.evaluate()["accuracy"],1)
            self.assertEqual(m.predict([[2,None]]), ["group,2"])
            self.assertEqual(sum(map(len,m.splits_.values())),60)
            self.assertEqual(len(set(sum(m.splits_.values(),[]))),60)
            self.assertEqual(m.splits_,data.split(stratify=True))
            self.assertEqual(m.evaluate("validation")["accuracy"],1)

    def test_leakage(self):
        y = list(range(20))
        X = [[float(i),1] for i in y]
        for scale in ("standard","minmax",None):
            data = axon.Dataset(X,y,scale=scale)
            changed = [r[:] for r in X]
            parts = data.split()
            for i in parts["test"]+parts["validation"]:
                changed[i] = [1e9,-1e9]
            a = axon.Regressor().fit(data,epochs=5)
            b = axon.Regressor().fit(axon.Dataset(changed,y,scale=scale),epochs=5)
            self.assertEqual(a.predict([[None,1],[2,1]]),b.predict([[None,1],[2,1]]))
            self.assertEqual(a.loss_,b.loss_)
            self.assertIn("r2",a.evaluate())

    def test_binary(self):
        m = axon.Classifier().fit(axon.Dataset([[0],[1]]*10,["a","b"]*10),epochs=60)
        self.assertEqual(m.predict([[0],[1]]),["a","b"])
        self.assertAlmostEqual(sum(m.predict_proba([[1]])[0]),1)
        scores = m._metrics(["a","a","b","b"],["a","a","a","b"])
        self.assertAlmostEqual(scores["f1"],(4/5+2/3)/2)
        self.assertEqual(scores["accuracy"],.75)
        self.assertEqual(scores["confusion_matrix"],[[2,0],[1,1]])

    def test_regression_metrics(self):
        scores = axon.Regressor()._metrics([1,3],[2,2])
        self.assertEqual(scores,dict(mse=1,mae=1,rmse=1,r2=0))
        self.assertIsNone(axon.Regressor()._metrics([2],[2])["r2"])

    def test_errors(self):
        with self.assertRaises(ValueError):
            axon.Dataset([[1],[None]],[1,2],missing="error")
        with self.assertRaises(ValueError):
            axon.Dataset([[1],[2,3]],[1,2])
        with self.assertRaises(ValueError):
            axon.Regressor().fit(axon.Dataset([[None]]*5,[1]*5))
        with self.assertRaises(RuntimeError):
            axon.Classifier().evaluate()
        tiny = axon.Classifier().fit(axon.Dataset([[1],[2]],[0,1]),epochs=1)
        with self.assertRaises(ValueError):
            tiny.evaluate()


class ArchiveTests(unittest.TestCase):
    def test_estimators(self):
        import tempfile
        from pathlib import Path
        import zipfile
        X = [[None,1],[2,4],[3,7]]*10
        for cls, labels in [(axon.Classifier,["red","blue","green"]),
                            (axon.Classifier,[42,11,11]),(axon.Regressor,[1.,2.,3.])]:
            y = labels*10
            model = cls([5]).fit(axon.Dataset(X,y,scale="minmax"),epochs=15)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"model.axon"
                model.save(path)
                saved = axon.load(path)
                self.assertEqual(saved.predict(X), model.predict(X))
                self.assertEqual(saved.score_data(X,y),model.score_data(X,y))
                with self.assertRaises(ValueError):
                    saved.evaluate()
                with zipfile.ZipFile(path) as z:
                    self.assertEqual(sorted(z.namelist()),["metadata.json","network.bin"])
                path.write_bytes(path.read_bytes()[:40])
                with self.assertRaises(ValueError):
                    axon.load(path)

    def test_inconsistent_archive(self):
        import tempfile
        import json
        from pathlib import Path
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.axon"
            axon.Classifier([4]).fit(axon.Dataset([[0],[1]]*8,["a","b"]*8),epochs=2).save(path)
            with ZipFile(path) as z:
                meta = json.loads(z.read("metadata.json"))
                native = z.read("network.bin")
            for change in ({"classes":[]},{"layers":[5]},{"classes":[None,"b"]},
                           {"activation":"relu" if meta["activation"] != "relu" else "tanh"}):
                with ZipFile(path,"w") as z:
                    z.writestr("network.bin",native)
                    z.writestr("metadata.json",json.dumps({**meta,**change}))
                with self.assertRaises(ValueError):
                    axon.load(path)


class MonitoringTests(unittest.TestCase):
    def test_tracking_preserves_training(self):
        X = [[i, i%4] for i in range(60)]
        for estimator, labels in [(axon.Classifier, [i%2 for i in range(60)]),
                                  (axon.Classifier, [i%3 for i in range(60)]),
                                  (axon.Regressor, list(range(60)))]:
            data = axon.Dataset(X, labels)
            plain = estimator([4]).fit(data, epochs=6, batch=8, reset=True)
            tracked = estimator([4]).fit(data, epochs=6, batch=8, reset=True, history=True)
            self.assertEqual(plain._outputs(X), tracked._outputs(X))
            self.assertEqual(plain.loss_, tracked.loss_)
            self.assertEqual(len(tracked.history_), 6)
            self.assertEqual(plain.history_, [])
            self.assertIsNotNone(tracked.best_epoch_)
            if estimator == axon.Regressor:
                self.assertAlmostEqual(tracked.history_[-1]["val_loss"],
                                       tracked.evaluate("validation")["mse"])

    def test_restore_and_callback(self):
        data = axon.Dataset([[i] for i in range(100)], [i%2 for i in range(100)])
        epochs = []
        def observe(record):
            epochs.append(record.pop("epoch"))
        model = axon.Classifier([3]).fit(data, epochs=30, patience=2,
                                        min_delta=100, callbacks=[observe])
        self.assertEqual(epochs, [1, 2, 3])
        best = min(model.history_, key=lambda row: row["val_loss"])
        self.assertEqual(model.best_epoch_, best["epoch"])
        ref = axon.Classifier([3]).fit(data, epochs=model.best_epoch_)
        self.assertEqual(model.predict_proba(data.X), ref.predict_proba(data.X))
        self.assertEqual(model.loss_, ref.loss_)
        self.assertEqual(model.summary()["parameters"], 10)

    def test_no_validation(self):
        data = axon.Dataset([[i] for i in range(20)], list(range(20)), validation_size=0)
        model = axon.Regressor()
        with self.assertRaises(RuntimeError):
            model.summary()
        for opts in [dict(patience=0), dict(patience=1), dict(min_delta=-1)]:
            with self.assertRaises(ValueError):
                model.fit(data, **opts)
        model.fit(data, epochs=2, history=True)
        self.assertIsNone(model.history_[0]["val_loss"])
        self.assertIsNone(model.best_epoch_)


class ReplayTests(unittest.TestCase):
    X = [[0, 0], [1, 0], [0, 1], [1, 1]]
    y = [0, 1, 1, 0]

    def network(self):
        return axon.Sequential([
            axon.Dense(2, 5, "relu"), axon.Dropout(.4),
            axon.Dense(5, 1, "sigmoid"), axon.Dense(1, 1, "sigmoid")
        ], seed=15)

    def test_hidden_indices_and_shape(self):
        net = self.network()
        first = net.encode(self.X, layer=0)
        last = net.encode(self.X)
        self.assertEqual(first, net.encode(self.X, -2))
        self.assertEqual(last, net.encode(self.X, 1))
        self.assertEqual([len(row) for row in first], [5] * 4)
        self.assertTrue(all(v >= 0 for row in first for v in row))
        self.assertEqual([len(row) for row in last], [1] * 4)
        self.assertTrue(all(0 < row[0] < 1 for row in last))
        first[0][0] = -1
        self.assertNotEqual(first, net.encode(self.X, 0))

    def test_invalid_features(self):
        net = self.network()
        for layer in (-3, 2):
            with self.assertRaises(ValueError):
                net.encode(self.X, layer)
        with self.assertRaises(ValueError):
            axon.ANN([2, 1]).encode(self.X)
        with self.assertRaises(ValueError):
            net.encode([[1]])
        self.assertEqual(len(axon.ANN([2, 3, 1]).encode(self.X)[0]), 3)

    def test_one_step_and_dropout_state(self):
        for opt in ("sgd", "momentum", "nesterov", "adam", "adamw", "adagrad", "rmsprop"):
            with self.subTest(optimizer=opt):
                a, b = self.network(), self.network()
                for n in (4, 2, 3):
                    options = dict(lr=.01, optimizer=opt, decay=.1, clip_norm=.5)
                    self.assertEqual(a.encode(self.X), a.encode(self.X))
                    loss = a.train_batch(self.X[:n], self.y[:n], **options)
                    reference = b.train(self.X[:n], self.y[:n], epochs=1, batch=n, **options)
                    self.assertEqual(loss, reference)
                    self.assertEqual(a.predict(self.X), b.predict(self.X))

    def test_batch_default_and_resume(self):
        import tempfile
        from pathlib import Path
        a, b = self.network(), self.network()
        for net in (a, b):
            net.train(self.X, self.y, epochs=1, batch=2)
            net.train_batch(self.X, self.y)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replay.ann"
            a.save(path)
            restored = axon.load(path)
            self.assertEqual(restored.encode(self.X), a.encode(self.X))
            self.assertEqual(restored.train(self.X, self.y, epochs=1),
                             b.train(self.X, self.y, epochs=1, batch=2))
            self.assertEqual(restored.predict(self.X), b.predict(self.X))

    def test_reject_batch_overrides(self):
        for key in ("batch", "epochs"):
            with self.assertRaises(TypeError):
                self.network().train_batch(self.X, self.y, **{key: 2})


class InspectionTests(unittest.TestCase):
    def test_layout_and_copy(self):
        net = axon.ANN([2, 3, 2], task="regression")
        self.assertEqual(net.parameter_count(), 17)
        params = net.parameters()
        self.assertEqual(len(params), 17)
        params[0] += 1
        self.assertNotEqual(params, net.parameters())
        # Row-major output weights followed by both output biases.
        linear = axon.ANN([2, 2], task="regression")
        x = [[2, -3]]
        a, b = linear.predict(x)[0]
        self.assertEqual(linear.gradients(X=x, y=[[0, 0]]),
                         [2*a, -3*a, 2*b, -3*b, a, b])

    def test_gradient_matches_sgd(self):
        x = [[.2, .7], [-.6, .1], [.4, -.2]]
        for task, width, y in [("multiclass", 3, [0, 2, 1]),
                               ("regression", 1, [1., .2, .5]),
                               ("binary", 1, [1, 0, 1])]:
            net = axon.ANN([2, 4, width], task=task)
            before = net.parameters()
            grads = net.gradients(x, y)
            self.assertEqual(len(grads), net.parameter_count())
            net.train_batch(x, y, lr=.05, optimizer="sgd")
            for old, new, g in zip(before, net.parameters(), grads):
                self.assertAlmostEqual(old - .05*g, new, places=13)

    def test_unchanged_checkpoint_and_next_step(self):
        from pathlib import Path
        import tempfile
        net = axon.Sequential([axon.Dense(2, 4, "tanh"), axon.Dropout(.4),
                               axon.Dense(4, 1, "sigmoid")])
        x, y = [[1, 0], [0, 1]], [1, 0]
        net.train_batch(x, y, optimizer="adamw", clip_norm=.1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            net.save(path)
            before = path.read_bytes()
            control = axon.load(path)
            self.assertEqual(net.gradients(x, y), net.gradients(x, y))
            self.assertEqual(net.parameters(), control.parameters())
            net.save(path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(net.train_batch(x, y), control.train_batch(x, y))
            self.assertEqual(net.parameters(), control.parameters())

    def test_auto_and_invalid_inputs(self):
        net = axon.ANN([2, 2])
        net.gradients([[1, 2]], [1])
        with self.assertRaises(RuntimeError):
            net.predict([[1, 2]])
        net = axon.ANN([2, 2], task="multiclass")
        before = net.parameters()
        for x, y in [([[1]], [0]), ([[1, 2]], [[0, 0]]),
                     ([[1, 2]], [0, 1]), ([[float("nan"), 1]], [0])]:
            with self.assertRaises(ValueError):
                net.gradients(x, y)
        self.assertEqual(before, net.parameters())


class FreezeTests(unittest.TestCase):
    x, y = [[1, .2], [.1, 1]], [0, 1]

    def model(self):
        return axon.ANN([2, 4, 2], activation="tanh", task="multiclass", seed=7)

    def test_pause_and_resume(self):
        for opt in ("sgd", "momentum", "nesterov", "adam", "adamw", "adagrad", "rmsprop"):
            with self.subTest(optimizer=opt):
                net = self.model()
                options = dict(optimizer=opt, weight_decay=.1 if opt == "adamw" else 0)
                net.train_batch(self.x, self.y, **options)
                before, keys = net.parameters(), net.encode(self.x)
                net.freeze(0)
                self.assertEqual(net.trainable_parameter_count(), 10)
                net.train(self.x, self.y, epochs=2, **options)
                net.train_batch(self.x, self.y, **options)
                self.assertEqual(keys, net.encode(self.x))
                self.assertEqual(before[:12], net.parameters()[:12])
                self.assertNotEqual(before[12:], net.parameters()[12:])
                net.unfreeze(0)
                net.train_batch(self.x, self.y, **options)
                self.assertNotEqual(before[:12], net.parameters()[:12])

    def test_middle_backprop(self):
        net = axon.ANN([2, 3, 4, 1], activation="tanh", task="binary")
        net.freeze(1)
        before = net.parameters()
        net.train_batch(self.x, self.y)
        after = net.parameters()
        self.assertNotEqual(before[:9], after[:9])
        self.assertEqual(before[9:25], after[9:25])
        self.assertNotEqual(before[25:], after[25:])

    def test_indices(self):
        net = self.model()
        with self.assertRaises(TypeError):
            net.freeze(True)
        for i in (-3, 2):
            with self.assertRaises(ValueError):
                net.freeze(i)
        grad = net.gradients(self.x, self.y)
        for i in (-1, 1, 0):
            net.freeze(i)
        self.assertEqual(net.frozen_layers(), [0, 1])
        self.assertEqual(net.trainable_parameter_count(), 0)
        self.assertEqual(net.gradients(self.x, self.y), grad)
        with self.assertRaises(ValueError):
            net.train_batch(self.x, self.y)
        net.unfreeze(-1)
        self.assertEqual(net.frozen_layers(), [0])

    def test_clip(self):
        from math import hypot
        net = self.model()
        net.freeze(0)
        before = net.parameters()
        g = net.gradients(self.x, self.y)[12:]
        net.train_batch(self.x, self.y, optimizer="sgd", lr=.1, clip_norm=.001)
        for a, b, v in zip(before[12:], net.parameters()[12:], g):
            self.assertAlmostEqual(a - b, .0001 * v / hypot(*g), places=12)

    def test_dropout(self):
        def run(extra):
            net = axon.Sequential([axon.Dense(2, 4, "tanh"), *extra,
                                   axon.Dense(4, 1, "sigmoid")], seed=4)
            net.freeze(0)
            net.train_batch(self.x, self.y)
            return net.parameters()
        self.assertEqual(run([]), run([axon.Dropout(.8)]))

    def test_resume(self):
        import tempfile
        from pathlib import Path
        net = self.model()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "freeze.ann"
            net.train_batch(self.x, self.y, optimizer="adamw")
            net.save(path)
            self.assertEqual(path.read_bytes()[:4], b"ANN3")
            self.assertEqual(axon.load(path).frozen_layers(), [])
            net.freeze(0)
            net.train_batch(self.x, self.y, optimizer="adamw")
            net.save(path)
            other = axon.load(path)
            self.assertEqual(other.frozen_layers(), [0])
            for model in (net, other):
                model.train_batch(self.x, self.y, optimizer="adamw")
                model.unfreeze(0)
                model.train_batch(self.x, self.y, optimizer="adamw")
            self.assertEqual(net.parameters(), other.parameters())
            raw = path.read_bytes()
            for bad in (raw[:-1], raw[:-4] + b"\xff"*4):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    axon.load(path)


class WorkspaceTests(unittest.TestCase):
    def test_reuse_matches_fresh_buffers(self):
        cached, fresh = ReplayTests().network(), ReplayTests().network()
        for n, batch in [(1, 1), (4, 3), (2, 2), (4, 4), (3, 1)] * 4:
            fresh.clear_workspace()
            losses = [net.train(ReplayTests.X[:n], ReplayTests.y[:n], epochs=2,
                                batch=batch) for net in (cached, fresh)]
            self.assertEqual(losses[0], losses[1])
            self.assertEqual(cached.parameters(), fresh.parameters())

    def test_clear_preserves_checkpoint(self):
        from pathlib import Path
        import tempfile
        net = ReplayTests().network()
        net.train_batch(ReplayTests.X, ReplayTests.y)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.ann"
            net.save(path)
            before = path.read_bytes()
            net.clear_workspace()
            net.clear_workspace()
            net.save(path)
            self.assertEqual(path.read_bytes(), before)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        self.client = Mock()
        self.collection = self.client.create_collection.return_value
        self.net = axon.ANN([2, 4, 3], activation="tanh", task="multiclass")
        self.net.freeze(0)
        self.memory = axon.ReplayMemory(self.net, "test", create=True, client=self.client)

    def test_roundtrip(self):
        from types import SimpleNamespace
        self.collection.insert.return_value = 7
        self.assertEqual(self.memory.add([1, .25], 1), 7)
        record = SimpleNamespace(live=True, **self.collection.insert.call_args.kwargs)
        self.collection.search.return_value = [SimpleNamespace(id=7, score=.9)]
        self.collection.get.return_value = record
        self.client.list_collections.return_value = [self.memory.name]
        self.client.collection.return_value = self.collection
        other = axon.ReplayMemory(self.net, "test", client=self.client)
        keys = self.net.encode([[1, .25]])
        before = self.net.parameters()
        loss, hits = other.train_step([.6, .4], 2)
        self.assertEqual(hits, [axon.ReplaySample(7, (1., .25), 1, .9)])
        self.assertGreater(loss, 0)
        self.assertEqual(keys, self.net.encode([[1, .25]]))
        self.assertNotEqual(before, self.net.parameters())
        self.collection.insert.assert_called_once()

    def test_encoder_drift(self):
        self.net.unfreeze(0)
        with self.assertRaises(ValueError):
            self.memory.search([1, 0])
        self.net.train_batch([[1, 0]], [1])
        self.net.freeze(0)
        with self.assertRaises(ValueError):
            self.memory.add([1, 0], 1)
        self.client.list_collections.return_value = [self.memory.name]
        with self.assertRaises(ValueError):
            axon.ReplayMemory(self.net, "test", client=self.client)

    def test_invalid_data(self):
        for x, label in [([1], 0), ([1, 0], 3), ([1, 0], True),
                         ([0, 0], 0), ([float("nan"), 1], 1)]:
            with self.assertRaises(ValueError):
                self.memory.add(x, label)
        self.collection.insert.assert_not_called()

    def test_corrupt_record_blocks_update(self):
        from types import SimpleNamespace
        self.memory.add([1, 0], 0)
        tag = self.collection.insert.call_args.kwargs["tag"]
        before = self.net.parameters()
        self.collection.search.return_value = [SimpleNamespace(id=1, score=1)]
        for t, data in [("other", "[[1,0],0]"), (tag, "[[1,0],5]"), (tag, "bad")]:
            self.collection.get.return_value = SimpleNamespace(live=True, title=data, tag=t)
            with self.assertRaises(ValueError):
                self.memory.train_step([1, 0], 1)
        self.assertEqual(before, self.net.parameters())

    def test_empty_memory(self):
        self.collection.search.return_value = []
        loss, hits = self.memory.train_step([1, 0], 0)
        self.assertEqual(hits, [])
        self.assertGreater(loss, 0)

    def test_interference_head_only(self):
        import math
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        samples = [axon.ReplaySample(5, (.8, .1), 2, .99),
                   axon.ReplaySample(7, (.1, .9), 1, .81)]
        query = [.7, .7]
        with tempfile.TemporaryDirectory() as folder, patch.object(
                self.memory, "search", return_value=samples) as search:
            path = Path(folder) / "state.ann"
            self.net.save(path)
            before = path.read_bytes()
            control = axon.load(path)
            result = self.memory.select(query, 2, k=1, candidates=2, strategy="interference")
            search.assert_called_once_with(tuple(query), 2)
            self.net.save(path)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(result[0].id, 7)
            self.assertEqual(result[0].score, .81)
            # 2 inputs * 4 hidden units + 4 biases precede the trainable head.
            a = self.net.gradients([query], [2])[12:]
            b = self.net.gradients([[.1, .9]], [1])[12:]
            expected = sum(x*y for x, y in zip(a, b)) / (math.hypot(*a)*math.hypot(*b))
            self.assertAlmostEqual(result[0].gradient_cosine, expected, places=13)
            loss, chosen = self.memory.train_step(query, 2, k=1, candidates=2,
                                                  strategy="interference", lr=.03)
            self.assertEqual(chosen, result)
            self.assertEqual(loss, control.train_batch([query, [.1, .9]], [2, 1], lr=.03))
            self.assertEqual(self.net.parameters(), control.parameters())

    def test_selection_arguments(self):
        for args in [dict(k=True), dict(k=0), dict(candidates=1), dict(candidates=1001),
                     dict(candidates=True), dict(strategy="unknown")]:
            with self.assertRaises(ValueError):
                self.memory.select([1, 0], 1, **dict({"strategy": "interference"}, **args))
        with self.assertRaises(ValueError):
            self.memory.select([1, 0], 1, candidates=4)
        self.collection.search.assert_not_called()

    def test_interference_empty_and_frozen(self):
        self.collection.search.return_value = []
        self.assertEqual(self.memory.select([1, 0], 1, strategy="interference"), [])
        self.net.freeze(-1)
        with self.assertRaises(ValueError):
            self.memory.select([1, 0], 1, strategy="interference")

    def test_zero_direction_and_ties(self):
        from unittest.mock import Mock, patch
        samples = [axon.ReplaySample(i, (1., .2), 0, .9) for i in (3, 2, 1)]
        model = Mock()
        model.trainable_parameter_count.return_value = 2
        with patch.object(self.memory, "search", return_value=samples), patch.object(
                self.memory, "model", model):
            model.gradients.return_value = [0, 0]
            self.assertEqual(self.memory.select([1, 0], 1, strategy="interference"), samples[:2])
            model.gradients.side_effect = [[1, 0], [0, 0], [1, 0], [1, 0]]
            ranked = self.memory.select([1, 0], 1, k=4, strategy="interference")
            self.assertEqual([s.id for s in ranked], [2, 1, 3])
            self.assertIsNone(ranked[-1].gradient_cosine)


class CNNTests(unittest.TestCase):
    def test_batch(self):
        layers = [axon.Conv2D(1, 2, (2, 3), padding=(1, 1), activation="relu"),
                  axon.MaxPool2D(2), axon.Conv2D(2, 3, 1), axon.AvgPool2D(2),
                  axon.Flatten(), axon.Dense(3, activation="softmax")]
        a = axon.Sequential(layers)
        batch = [[[[i+j+k for i in range(8)] for j in range(8)]] for k in range(2)]
        result = a.predict(batch)
        self.assertEqual(result, axon.Sequential(layers).predict(batch))
        self.assertEqual(result[0], a.predict(batch[:1])[0])
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(sum(result[0]), 1)
        with self.assertRaises(ValueError):
            a.predict([[[[1.0]]]])

    def test_reference(self):
        from random import Random
        from math import sqrt
        for pool, expected in [(axon.MaxPool2D, 4), (axon.AvgPool2D, 2.5)]:
            model = axon.Sequential([axon.Conv2D(1,1,1), pool(2),
                                     axon.Flatten(), axon.Dense(1,1)])
            weight = Random(42).uniform(-sqrt(3),sqrt(3))
            dense = axon.Sequential([axon.Dense(1,1)])
            self.assertAlmostEqual(model.predict([[[[1,2],[3,4]]]])[0],
                                   dense.predict([[expected*weight]])[0])

    def test_invalid(self):
        C, F, D = axon.Conv2D, axon.Flatten, axon.Dense
        for layers in ([C(1,2,1),D(1)], [C(1,2,1),C(1,1,1),F(),D(1)],
                       [C(1,2,1),F(),F(),D(1)], [D(1)]):
            with self.assertRaises(ValueError):
                axon.Sequential(layers)
        model = axon.Sequential([C(1,1,2), F(), D(1)])
        for data in ([], [[1]], [[[[1],[2,3]]]], [[[[1]]]], [[[[1,2],[3,float("nan")]]]]):
            with self.assertRaises(ValueError):
                model.predict(data)
        self.assertEqual(len(model.predict([[[[1,2],[3,4]]]])), 1)

    def test_native_lengths(self):
        from ann import _spatial
        for weights, bias in [([], [0]), ([1], []), ([1,2], [0])]:
            with self.assertRaises(ValueError):
                _spatial([1], (1,1,1,1), (1,1,1,1,1,0,0,0), weights, bias)


class CNNTrainingTests(unittest.TestCase):
    X = [[[[v, v], [v, v]]] for v in (-1., 1., -.5, .5, 1.)]
    y = [0, 1, 0, 1, 1]

    def make(self, output="softmax"):
        return axon.Sequential([axon.Conv2D(1, 3, 1), axon.AvgPool2D(2),
                                axon.Flatten(), axon.Dense(2 if output=="softmax" else 1,
                                                           activation=output)])

    def test_updates(self):
        m = self.make()
        m.predict(self.X)
        weights = m._ops[0][1].copy()
        params = m._dense.parameters()
        loss = m.train(self.X, self.y, epochs=12, batch=2, lr=.1)
        self.assertNotEqual(weights, m._ops[0][1])
        self.assertNotEqual(params, m._dense.parameters())
        self.assertEqual(loss, m.loss_history[-1])
        self.assertLess(loss, m.loss_history[0])
        other = self.make()
        for _ in range(12):
            other.train(self.X, self.y, batch=2, lr=.1)
        self.assertEqual(m.predict(self.X), other.predict(self.X))

    def test_partial_batch(self):
        for output in ("softmax", "sigmoid", "linear"):
            a, b = self.make(output), self.make(output)
            loss = a.train(self.X, self.y, batch=4, shuffle=False)
            first = b.train(self.X[:4], self.y[:4], shuffle=False)
            last = b.train(self.X[4:], self.y[4:], shuffle=False)
            self.assertAlmostEqual(loss, (4*first+last)/5)
            self.assertEqual(a.predict(self.X), b.predict(self.X))

    def test_relu_mask(self):
        m = axon.Sequential([axon.Conv2D(1,1,1,activation="relu"),
                             axon.Flatten(), axon.Dense(1)])
        m._ops[0][1][0] = 1.
        m.train(self.X[:1], [1.])
        self.assertEqual(m._ops[0][1:], ([1.], [0.]))

    def test_invalid(self):
        m = self.make()
        before = m.predict(self.X)
        for opts in (dict(lr=float("nan")), dict(lr=0), dict(epochs=0), dict(batch=-1)):
            with self.assertRaises(ValueError):
                m.train(self.X,self.y,**opts)
        with self.assertRaises(ValueError):
            m.train(self.X, self.y[:-1]+[2], batch=1)
        self.assertEqual(before, m.predict(self.X))
        self.assertEqual(m.loss_history, [])


class CNNReplayTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        self.client = Mock()
        self.col = self.client.create_collection.return_value
        self.image = [[[1., 2.], [3., 4.]]]
        self.model = axon.Sequential([axon.Conv2D(1,2,1), axon.Flatten(),
                                      axon.Dense(3,activation="softmax")])
        self.features = self.model.encode([self.image])
        self.mem = axon.CNNReplayMemory(self.model, "test", create=True, client=self.client)
        self.col.insert.return_value = 7
        self.assertEqual(self.mem.add(self.image,1),7)
        args, kwargs = self.col.insert.call_args
        self.assertEqual(args[0], self.features[0])
        self.record = SimpleNamespace(live=True, vector=args[0], **kwargs)
        self.col.get.return_value = self.record
        self.col.search.return_value = [SimpleNamespace(id=7, score=1.)]

    def test_head_only(self):
        head = self.model._dense
        before = head.parameters()
        expected = head.gradients(self.features*2, [2,1])
        loss, ids = self.mem.train_batch([self.image],[2],lr=.05)
        self.assertEqual(ids,[7])
        self.assertGreater(loss,0)
        # Native multiply-add can round once on ARM64, Python rounds twice.
        from math import ulp
        for actual, p, grad in zip(head.parameters(), before, expected, strict=True):
            self.assertAlmostEqual(actual, p-.05*grad,
                                   delta=2*ulp(max(abs(p), abs(.05*grad))))
        self.assertEqual(self.model.encode([self.image]),self.features)
        self.assertEqual(self.mem.search(self.image)[0].label,1)

    def test_explicit_ids(self):
        self.assertEqual(self.mem.train_batch([self.image],[2],ids=[7,7])[1],[7,7])
        self.assertEqual(self.mem.train_batch([self.image],[2],ids=[])[1],[])
        self.col.search.assert_not_called()

    def test_drift(self):
        self.model.train([self.image],[0])
        with self.assertRaisesRegex(ValueError,"encoder changed"):
            self.mem.search(self.image)

    def test_invalid(self):
        before = self.model._dense.parameters()
        for key, value in [("tag","wrong"), ("live",False), ("title","9"),
                           ("vector",[0.]*8), ("vector",[1.])]:
            saved = getattr(self.record,key)
            setattr(self.record,key,value)
            with self.assertRaises(ValueError):
                self.mem.train_batch([self.image],[0])
            setattr(self.record,key,saved)
        self.assertEqual(before,self.model._dense.parameters())


class CNNCheckpointTests(unittest.TestCase):
    def test_resume(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        X, y = CNNTrainingTests.X, CNNTrainingTests.y
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model.axon"
            for pool in (axon.MaxPool2D, axon.AvgPool2D):
                m = axon.Sequential([axon.Conv2D(1,3,1,activation="relu"),pool(2),
                                     axon.Flatten(),axon.Dense(4,activation="tanh"),
                                     axon.Dense(2,activation="softmax")])
                with self.assertRaises(ValueError):
                    m.save(path)
                m.train(X,y,epochs=3,batch=2)
                m.save(path)
                other = axon.load(path)
                self.assertEqual(m.encode(X),other.encode(X))
                self.assertEqual(m.predict(X),other.predict(X))
                self.assertEqual(m.train(X,y,batch=2),other.train(X,y,batch=2))
                self.assertEqual(m.loss_history,other.loss_history)
                self.assertEqual(m.predict(X),other.predict(X))
                other.save(path)
                self.assertEqual(m.predict(X),axon.load(path).predict(X))

    def test_invalid_archive(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from zipfile import ZipFile
        model = CNNTrainingTests().make()
        model.predict(CNNTrainingTests.X)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cnn.axon"
            model.save(path)
            with ZipFile(path) as z:
                raw = z.read("cnn.json")
                native = z.read("network.bin")
            for key, value in (("version",99),("shape",[1,20,20]),("ops",[]),
                               ("history",[float("nan")]),("rng",[3,[],None])):
                with ZipFile(path,"w") as z:
                    z.writestr("network.bin",native)
                    z.writestr("cnn.json",json.dumps({**json.loads(raw),key:value}))
                with self.assertRaises(ValueError):
                    axon.load(path)


class CNNAdaptiveTests(unittest.TestCase):
    def test_resume_and_switch(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        X, y = CNNTrainingTests.X, CNNTrainingTests.y
        for kind in ("adam", "adamw"):
            model = CNNTrainingTests().make()
            opts = dict(optimizer=kind, weight_decay=.01 if kind=="adamw" else 0, batch=2)
            model.train(X,y,epochs=2,**opts)
            self.assertEqual(model._adaptive[:2], (kind,6))
            with TemporaryDirectory() as folder:
                path = Path(folder)/"cnn"
                model.save(path)
                other = axon.load(path)
            self.assertEqual(model._adaptive,other._adaptive)
            self.assertEqual(model.train(X,y,**opts),other.train(X,y,**opts))
            self.assertEqual(model.predict(X),other.predict(X))
            model.train(X,y,reset=True,**opts)
            self.assertEqual(model._adaptive[1],3)
            model.train(X,y,optimizer="adamw" if kind=="adam" else "adam")
            self.assertEqual(model._adaptive[1],1)
            model.train(X,y)
            self.assertIsNone(model._adaptive)

    def test_validation(self):
        X,y = CNNTrainingTests.X, CNNTrainingTests.y
        model = CNNTrainingTests().make()
        model.train(X,y,optimizer="adam")
        state = model._adaptive
        before = model.predict(X)
        for opts in (dict(optimizer="unknown"), dict(optimizer="adam", weight_decay=.1),
                     dict(optimizer="adamw", weight_decay=-.1), dict(reset=1),
                     dict(optimizer="adamw",weight_decay=float("nan"))):
            with self.assertRaises(ValueError):
                model.train(X,y,**opts)
        self.assertEqual(before,model.predict(X))
        self.assertIs(state,model._adaptive)

    def test_invalid_moments(self):
        from zipfile import ZipFile
        from pathlib import Path
        from tempfile import TemporaryDirectory
        m = CNNTrainingTests().make()
        m.train(CNNTrainingTests.X,CNNTrainingTests.y,optimizer="adam")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cnn"
            m.save(path)
            with ZipFile(path) as z:
                entries = {name:z.read(name) for name in z.namelist()}
            for data in (b"", b"\xff"*len(entries["moments.bin"])):
                with ZipFile(path,"w") as z:
                    for name, raw in entries.items():
                        z.writestr(name,data if name=="moments.bin" else raw)
                with self.assertRaises(ValueError):
                    axon.load(path)


class BatchNormTests(unittest.TestCase):
    X, y = CNNTrainingTests.X, CNNTrainingTests.y

    def make(self):
        return axon.Sequential([axon.Conv2D(1,2,1), axon.BatchNorm2D(2),
                                axon.MaxPool2D(2), axon.BatchNorm2D(2),
                                axon.Flatten(), axon.Dense(2,activation="softmax")])

    def test_resume(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        for kind in ("sgd","adam","adamw"):
            model = self.make()
            opts = dict(optimizer=kind,batch=3,lr=.003)
            model.train(self.X,self.y,**opts)
            with TemporaryDirectory() as folder:
                path = Path(folder)/"norm.axon"
                model.save(path)
                other = axon.load(path)
            self.assertEqual(model._norms,other._norms)
            self.assertEqual(model.predict(self.X),other.predict(self.X))
            self.assertEqual(model.train(self.X,self.y,**opts),other.train(self.X,self.y,**opts))
            self.assertEqual(model.predict(self.X),other.predict(self.X))

    def test_inference_and_failure(self):
        from copy import deepcopy
        model = self.make()
        model.train(self.X,self.y)
        stats = deepcopy(model._norms)
        before = model.predict(self.X)
        self.assertEqual(before[:1],model.predict(self.X[:1]))
        model.encode(self.X)
        with self.assertRaisesRegex(ValueError,"two values"):
            model.train(self.X[:1],self.y[:1])
        self.assertEqual(model._norms,stats)
        self.assertEqual(model.predict(self.X),before)

    def test_running_variance(self):
        model = axon.Sequential([axon.Conv2D(1,1,1),axon.BatchNorm2D(1,momentum=1),
                                 axon.Flatten(),axon.Dense(1)])
        model._ops[0][1][0] = 1.
        model.train([[[[1.,3.]]]], [1.])
        self.assertEqual(model._norms[1][2:],([2.],[2.]))
        model.train([[[[2.,2.]]]], [0.])
        self.assertEqual(model._norms[1][3],[0.])

    def test_invalid(self):
        for kwargs in (dict(eps=0),dict(eps=float("inf")),dict(momentum=-1),
                       dict(momentum=float("nan")),dict(momentum=1.1)):
            with self.assertRaises(ValueError):
                axon.BatchNorm2D(2,**kwargs)
        with self.assertRaises(ValueError):
            axon.Sequential([axon.Conv2D(1,2,1),axon.BatchNorm2D(3),
                             axon.Flatten(),axon.Dense(1)])

    def test_replay_identity(self):
        from unittest.mock import Mock
        model = self.make()
        model.predict(self.X)
        memory = axon.CNNReplayMemory(model, "bn", client=Mock(), create=True)
        model._norms[1][2][0] += 1
        with self.assertRaisesRegex(ValueError,"encoder changed"):
            memory.search(self.X[0])


class Dropout2DTests(unittest.TestCase):
    X, y = CNNTrainingTests.X, CNNTrainingTests.y

    def make(self, rate=.3):
        return axon.Sequential([axon.Conv2D(1,4,1), axon.BatchNorm2D(4),
                                axon.Dropout2D(rate), axon.AvgPool2D(2),
                                axon.Dropout2D(rate), axon.Flatten(),
                                axon.Dense(2,activation="softmax")])

    def test_channel_mask(self):
        import ann
        shape = (2,2,1,3)
        mask = bytes([0,1,1,0])
        out = ann._dropout2d(list(range(12)),shape,mask,.5)
        self.assertEqual(memoryview(out).cast("d").tolist(),
                         [0,0,0,6,8,10,12,14,16,0,0,0])
        for bad in (b"", bytes([1,1,1,2])):
            with self.assertRaises(ValueError):
                ann._dropout2d([1]*12,shape,bad,.5)

    def test_identity_and_inference(self):
        a, b = self.make(), self.make(0)
        state = a._drop_rng.getstate()
        self.assertEqual(a.predict(self.X),b.predict(self.X))
        self.assertEqual(a.encode(self.X),b.encode(self.X))
        self.assertEqual(a._drop_rng.getstate(),state)
        self.assertNotEqual(a.train(self.X,self.y), b.train(self.X,self.y))
        self.assertNotEqual(a._drop_rng.getstate(),state)
        self.assertEqual(a._rng.getstate(),b._rng.getstate())

    def test_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        for kind in ("sgd","adam","adamw"):
            model = self.make()
            opts = dict(optimizer=kind,batch=2)
            model.train(self.X,self.y,**opts)
            with TemporaryDirectory() as folder:
                path = Path(folder)/"cnn.axon"
                model.save(path)
                restored = axon.load(path)
            self.assertEqual(model.predict(self.X),restored.predict(self.X))
            self.assertEqual(model.train(self.X,self.y,**opts),restored.train(self.X,self.y,**opts))
            self.assertEqual(model.predict(self.X),restored.predict(self.X))
            self.assertEqual(model._drop_rng.getstate(),restored._drop_rng.getstate())

    def test_failed_batch(self):
        net = axon.Sequential([axon.Conv2D(1,2,1), axon.Dropout2D(),
                               axon.MaxPool2D(2), axon.BatchNorm2D(2),
                               axon.Flatten(), axon.Dense(1)])
        state = net._drop_rng.getstate()
        with self.assertRaises(ValueError):
            net.train(self.X[:1],[1])
        self.assertEqual(state,net._drop_rng.getstate())

    def test_invalid(self):
        for rate in (-.1, 1, float("nan"), True):
            with self.assertRaises(ValueError):
                axon.Dropout2D(rate)
        with self.assertRaises(ValueError):
            axon.Sequential([axon.Conv2D(1,2,1), axon.Flatten(),
                             axon.Dropout2D(.5), axon.Dense(1)])


class CNNInputTests(unittest.TestCase):
    def test_mixed_rows_and_order(self):
        from _axon_cnn import _batch
        x = [[[(1, 2), [3, 4]], [range(5, 7), (7, 8)]]]
        shape, values = _batch(x)
        self.assertEqual(shape, (1, 2, 2, 2))
        self.assertEqual(values, list(range(1, 9)))
        self.assertTrue(all(type(v) is float for v in values))

    def test_invalid_rows(self):
        from _axon_cnn import _batch
        for row in ([], [1], [1, 2, 3], "12", b"12", [None, 1], [[1], [2]]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                _batch([[[[1, 2], row]]])

    def test_oversized_row(self):
        from _axon_cnn import _batch
        with self.assertRaisesRegex(ValueError, "batch too large"):
            _batch([[[range(50_000_001)]]])
