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
