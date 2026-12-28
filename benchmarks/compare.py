"""Single-thread digits training comparison. Run with AXON installed."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import time
import statistics
import warnings
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import axon

X, y = load_digits(return_X_y=True)
X, T, y, labels = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
scaler = StandardScaler().fit(X)
X, T = scaler.transform(X), scaler.transform(T)
xl, yl, tl = X.tolist(), y.tolist(), T.tolist()
epochs, batch, lr = 10, 64, .003


def native(seed):
    m = axon.ANN([64,32,10],task="multiclass",seed=seed)
    return (lambda: m.train(xl,yl,epochs=epochs,batch=batch,lr=lr),
            lambda: np.argmax(m.predict(tl),axis=1))


def sklearn_model(seed):
    m = MLPClassifier((32,),activation="tanh",alpha=0,batch_size=batch,
                      learning_rate_init=lr,max_iter=epochs,random_state=seed,
                      n_iter_no_change=epochs+1)
    return lambda: m.fit(X,y), lambda: m.predict(T)


def numpy_model(seed):
    rng = np.random.default_rng(seed)
    def weights(i,j):
        limit = np.sqrt(6/(i+j))
        return rng.uniform(-limit,limit,(i,j))
    params = [weights(64,32),np.zeros(32),weights(32,10),np.zeros(10)]
    w,b,v,c = params
    moments = [np.zeros_like(p) for p in params]
    squares = [np.zeros_like(p) for p in params]

    def train():
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0,len(y),batch):
                ix = order[start:start+batch]
                h = np.tanh(X[ix]@w+b)
                z = h@v+c
                d = np.exp(z-z.max(axis=1,keepdims=True))
                d /= d.sum(axis=1,keepdims=True)
                d[np.arange(len(ix)),y[ix]] -= 1
                d /= len(ix)
                dh = (d@v.T)*(1-h*h)
                step += 1
                grads = [X[ix].T@dh,dh.sum(0),h.T@d,d.sum(0)]
                for p,m,s,g in zip(params,moments,squares,grads):
                    m[:] = .9*m+.1*g
                    s[:] = .999*s+.001*g*g
                    p -= lr*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1e-8)
    return train, lambda: (np.tanh(T@w+b)@v+c).argmax(1)


def pytorch(seed):
    torch.manual_seed(seed)
    nn = torch.nn
    m = nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,10)).double()
    for layer in (m[0],m[2]):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(m.parameters(),lr=lr)
    a,b,t = map(torch.from_numpy,(X,y,T))
    def train():
        for _ in range(epochs):
            for ix in torch.randperm(len(y)).split(batch):
                opt.zero_grad()
                nn.functional.cross_entropy(m(a[ix]),b[ix]).backward()
                opt.step()
    return train, lambda: m(t).argmax(1).tolist()


models = [native,numpy_model,sklearn_model]
print("NumPy",np.__version__,"sklearn",sklearn.__version__)
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    print("PyTorch unavailable")
else:
    print("PyTorch",torch.__version__)
    torch.set_num_threads(1)
    models.append(pytorch)
warnings.filterwarnings("ignore",category=ConvergenceWarning)
import csv, sys
rows = []
for factory in models:
    times, scores = [], []
    for seed in (0,41,42,43):
        train,predict = factory(seed)
        start = time.perf_counter()
        train()
        elapsed = time.perf_counter()-start
        if seed:
            times.append(elapsed*1000)
            scores.append(np.mean(np.asarray(predict())==labels))
            rows.append([factory.__name__,seed,elapsed*1000,float(scores[-1])])
    print(factory.__name__, "%.2f ms median, %.2f%% mean accuracy" %
          (statistics.median(times),100*statistics.mean(scores)))
if len(sys.argv)==2:
    with open(sys.argv[1],"w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["model","seed","milliseconds","accuracy"])
        writer.writerows(rows)
