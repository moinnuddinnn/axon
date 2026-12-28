import axon

X, y = [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]   # XOR
net = axon.ANN([2, 8, 1])
net.train(X, y, epochs=1000, lr=0.05)
print(net.predict(X))
