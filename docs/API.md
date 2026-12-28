# AXON 1.0 release candidate Python API

Install with Python 3.11–3.14 and a C17 toolchain using `python -m pip install .`.
For a compatible wheel, install its path directly. No numerical package is needed at runtime.

## Tabular data

`Dataset(X, y, test_size=.2, validation_size=.1, seed=42, scale="standard", missing="mean")`
takes rectangular numeric rows and one target per row. All arguments after y are keyword-only.
`Dataset.from_csv(path, target="label", **options)` expects a UTF-8 header and keeps non-target columns in file order.
Choose standard, minmax or None for scale. Blank, NA, NaN and ? features use the training mean unless missing="error".
Split fractions are rounded per class. A holdout can be empty for tiny datasets.
Use `data.split(stratify=True)` to inspect indices. Use separate manual splits for temporal or grouped observations.

## Estimators

```python
import axon as ax
model = ax.Classifier([16, 8], activation="relu", seed=42)
model.fit(ax.Dataset.from_csv("examples/points.csv", target="group"), epochs=100)
model.save("points.axon")
restored = ax.load("points.axon")
print(restored.predict([[None, 2.0]]))
print(restored.score_data([[0, 2], [-2, 0]], ["top", "left"]))
```

Classifier and Regressor default to one hidden layer of width 32 and tanh.
Each fit creates a fresh native network, returns self and accepts train options.
Inspect loss_, classes_ and splits_. Classifier.predict_proba returns columns
in classes_ order. predict decodes labels or returns regression values.
evaluate("test") and evaluate("validation") require the original fit.
score_data(X,y) evaluates explicit data. Classification returns accuracy,
macro precision/recall/F1, labels and a confusion matrix with actual rows.
Regression returns mse, mae, rmse and r2 (None for a constant target).

Estimator archives contain JSON metadata and a native ANN3 checkpoint.
They preserve the fitted transform and plain scalar labels, excluding raw rows.
Use trusted same-platform checkpoints. After loading, supply new labeled rows
to score_data. Fit starts over. Use native ANN for continuing training.

## Native models

ANN([inputs, hidden, outputs], activation="tanh", task="auto", seed=42)
accepts 2–16 positive widths. Prefer explicit binary, multiclass or regression.
Auto infers from first training targets and can misinterpret soft labels.
Use Sequential([Dense(2,8,"relu"), Dropout(.2), Dense(8,1,"sigmoid")])
for mixed layers. Hidden activations are tanh, relu or sigmoid.
Dense init is auto, he_uniform or xavier_uniform. Dropout rates are in [0,1).
Output/loss pairs are sigmoid/binary_cross_entropy, softmax/cross_entropy,
linear/mse. Sequential accepts keyword seed and optional matching loss.

train(X,y,epochs=1000,lr=.01,batch=32,verbose=False) returns last epoch
mean pre-update loss. Keyword optimizer accepts adam, adamw, sgd, momentum,
nesterov, adagrad or rmsprop. clip_norm and inverse-time decay default to zero.
weight_decay is for AdamW only. reset=True resets moments and step.
predict returns probabilities or regression outputs. save(path) and ax.load(path)
preserve optimizer and shuffle state across completed epochs.
