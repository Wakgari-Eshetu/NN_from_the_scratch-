"""Backward pass through the network using the chain rule."""

from src.layers.linear import Linear
from src.training.loss import cross_entropy


def backward(net, dlogits, reg=0.0):
    """Pass dlogits back through all layers and fill each layer's dW, db."""
    d = dlogits
    for layer in reversed(net.layers):
        if isinstance(layer, Linear):
            d = layer.backward(d)
            if reg > 0:
                layer.dW += reg * layer.W
        else:
            d = layer.backward(d)


def loss_and_grads(net, X, y, reg=0.0):
    """Forward + loss + backward in one call. Return the loss."""
    logits = net.forward(X)
    weights = [l.W for l in net.layers if isinstance(l, Linear)]
    loss, dlogits = cross_entropy(logits, y, weights, reg)
    backward(net, dlogits, reg)
    return loss


if __name__ == "__main__":
    import numpy as np

    from src.models.neural_network import NeuralNetwork

    rng = np.random.default_rng(0)
    net = NeuralNetwork((20, 16, 10), seed=1)
    X, y = rng.standard_normal((8, 20)), rng.integers(0, 10, 8)
    print("loss before:", round(loss_and_grads(net, X, y, reg=0.01), 4))
    for l in net.layers:
        if isinstance(l, Linear):
            l.W -= 0.5 * l.dW
            l.b -= 0.5 * l.db
    print("loss after one step:", round(loss_and_grads(net, X, y, reg=0.01), 4))
