"""Reproduce the Colab checks and plot the measurements made on this machine."""
from pathlib import Path
import csv
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
import axon as ax

out = Path("verification/results")
out.mkdir(exist_ok=True,parents=True)
X,y = load_iris(return_X_y=True)
rows = []
for seed in range(50):
    data = ax.Dataset(X.tolist(),y.tolist(),seed=seed)
    model = ax.Classifier([64,32],seed=seed)
    start = time.perf_counter()
    model.fit(data,epochs=200)
    elapsed = 1000*(time.perf_counter()-start)
    train,test = model.splits_["train"],model.splits_["test"]
    pred = model.predict(X[test].tolist())
    scores = model.evaluate()
    opts = dict(average="macro",labels=model.classes_,zero_division=0)
    expected = [metrics.accuracy_score(y[test],pred),
                *metrics.precision_recall_fscore_support(y[test],pred,**opts)[:3]]
    np.testing.assert_allclose([scores[k] for k in ("accuracy","precision","recall","f1")],
                               expected,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(scores["confusion_matrix"],
        metrics.confusion_matrix(y[test],pred,labels=model.classes_))
    ref = MLPClassifier((64,32),activation="tanh",alpha=0,batch_size=32,
                        learning_rate_init=.01,max_iter=200,n_iter_no_change=201,random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",ConvergenceWarning)
        start = time.perf_counter()
        scaler = StandardScaler().fit(X[train])
        ref.fit(scaler.transform(X[train]),y[train])
        ref_ms = 1000*(time.perf_counter()-start)
    rows.append([seed,scores["accuracy"],ref.score(scaler.transform(X[test]),y[test]),elapsed,ref_ms])
with (out/"iris.csv").open("w",newline="") as stream:
    writer = csv.writer(stream,lineterminator="\n")
    writer.writerow(["seed","axon_acc","sklearn_acc","axon_ms","sklearn_ms"])
    writer.writerows(rows)
r = np.array(rows)
print("Iris mean accuracies",r[:,1:3].mean(0),"median ms",np.median(r[:,3:],axis=0))
print("AXON sample SD",r[:,1].std(ddof=1),"seed 42",r[42])

x = np.linspace(-np.pi,np.pi,500)
net = ax.Regressor([64,64]).fit(ax.Dataset(x[:,None].tolist(),np.sin(x).tolist()),epochs=500,lr=.003)
fit = np.array(net.predict(x[:,None].tolist()))
ids = net.splits_["test"]
stats = net.evaluate()
np.testing.assert_allclose(stats["mse"],metrics.mean_squared_error(np.sin(x[ids]),fit[ids]))
print("Sine",stats)

with (out/"digits.csv").open() as stream:
    digits = list(csv.DictReader(stream))
fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
a,b,c,d = axes.flat
purple, teal = "#643ab0","#087f77"
a.plot(r[:,0],100*r[:,1],".-",color=purple)
a.axhline(100*r[:,1].mean(),color=teal,ls="--")
a.set(title="Iris  /  AXON held-out accuracy",xlabel="Seed",ylabel="Accuracy (%)")
b.plot(x,np.sin(x),color=teal,lw=3,label="sin(x)")
b.plot(x,fit,"--",color=purple,label="AXON")
b.set(title=f"Sine interpolation  /  test RMSE {stats['rmse']:.5f}",xlabel="x")
b.legend()
names = {"native":"AXON","numpy_model":"NumPy","sklearn_model":"scikit-learn","pytorch":"PyTorch"}
for i,(key,label) in enumerate(names.items()):
    values = [v for v in digits if v["model"]==key]
    if not values:
        continue
    times = [float(v["milliseconds"]) for v in values]
    c.barh(label,np.median(times),color=purple if i==0 else teal)
    c.scatter(times,[label]*len(times),color="#202738",s=18,zorder=3)
    d.scatter([100*float(v["accuracy"]) for v in values],[label]*len(values),color=purple if i==0 else teal)
c.set(title="Digits  /  median and individual times",xlabel="Training time (ms)")
d.set(title="Digits  /  held-out accuracy by run",xlabel="Accuracy (%)")
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.title.set_weight("bold")
fig.savefig(out/"overview.png",dpi=140)
