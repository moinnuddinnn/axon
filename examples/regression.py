"""Run with AXON installed."""
import axon as ax

X = [[i/50] for i in range(-50,51)]
data = ax.Dataset(X, [x*x for x, in X])
model = ax.Regressor([16,16]).fit(data, epochs=300)
print(model.evaluate())
print(model.predict([[.5]]))
