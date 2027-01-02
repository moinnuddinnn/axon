"""Inference smoke test on a synthetic 28x28 image. No trained weights."""
from axon import Sequential, Conv2D, MaxPool2D, Flatten, Dense

model = Sequential([
    Conv2D(1, 16, kernel_size=3, activation="relu"),
    MaxPool2D(2),
    Conv2D(16, 32, kernel_size=3, activation="relu"),
    MaxPool2D(2),
    Flatten(),
    Dense(10, activation="softmax"),
], seed=42)

image = [[float(i == j) for j in range(28)] for i in range(28)]
scores = model.predict([[image]])[0]
assert len(scores) == 10 and abs(sum(scores)-1) < 1e-12
print(f"CNN inference passed: {len(scores)} classes, probability sum {sum(scores):.6f}")
