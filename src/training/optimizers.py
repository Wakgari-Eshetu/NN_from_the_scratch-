"""Optimizers: SGD, Momentum, Nesterov and Adam. All update net.layers in place."""

import numpy as np

from src.layers.linear import Linear


def _params(net):
    return [(l.W, l.dW, l.b, l.db) for l in net.layers if isinstance(l, Linear)]


class SGD:
    def __init__(self, net, lr=0.1):
        self.net, self.lr = net, lr

    def step(self):
        for W, dW, b, db in _params(self.net):
            W -= self.lr * dW
            b -= self.lr * db


class Momentum:
    def __init__(self, net, lr=0.1, mu=0.9):
        self.net, self.lr, self.mu = net, lr, mu
        self.v = {}

    def step(self):
        mu = self.mu
        for W, dW, b, db in _params(self.net):
            if id(W) not in self.v:
                self.v[id(W)] = np.zeros_like(W)
                self.v[id(b)] = np.zeros_like(b)
            vW, vb = self.v[id(W)], self.v[id(b)]
            vW *= mu
            vW -= self.lr * dW
            W += vW
            vb *= mu
            vb -= self.lr * db
            b += vb


class Nesterov:
    def __init__(self, net, lr=0.1, mu=0.9):
        self.net, self.lr, self.mu = net, lr, mu
        self.v = {}

    def step(self):
        mu = self.mu
        for W, dW, b, db in _params(self.net):
            if id(W) not in self.v:
                self.v[id(W)] = np.zeros_like(W)
                self.v[id(b)] = np.zeros_like(b)
            vW, vb = self.v[id(W)], self.v[id(b)]
            vW_old = vW.copy()
            vb_old = vb.copy()
            vW *= mu
            vW -= self.lr * dW
            W += -mu * vW_old + (1 + mu) * vW
            vb *= mu
            vb -= self.lr * db
            b += -mu * vb_old + (1 + mu) * vb


class Adam:
    def __init__(self, net, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.net, self.lr = net, lr
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self):
        b1, b2 = self.beta1, self.beta2
        self.t += 1
        for W, dW, b, db in _params(self.net):
            for p, g in ((W, dW), (b, db)):
                if id(p) not in self.m:
                    self.m[id(p)] = np.zeros_like(p)
                    self.v[id(p)] = np.zeros_like(p)
                self.m[id(p)] = b1 * self.m[id(p)] + (1 - b1) * g
                self.v[id(p)] = b2 * self.v[id(p)] + (1 - b2) * g ** 2
                mhat = self.m[id(p)] / (1 - b1 ** self.t)
                vhat = self.v[id(p)] / (1 - b2 ** self.t)
                p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


if __name__ == "__main__":
    from src.models.neural_network import NeuralNetwork
    from src.training.backpropagation import loss_and_grads

    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((64, 20)), rng.integers(0, 10, 64)
    for cls, lr in ((SGD, 0.1), (Momentum, 0.1), (Nesterov, 0.1), (Adam, 0.01)):
        net = NeuralNetwork((20, 32, 10), seed=1)
        opt = cls(net, lr=lr)
        first = None
        for _ in range(50):
            loss = loss_and_grads(net, X, y, reg=0.0)
            first = loss if first is None else first
            opt.step()
        print(f"{cls.__name__:9s} loss {first:.3f} -> {loss:.3f}")
