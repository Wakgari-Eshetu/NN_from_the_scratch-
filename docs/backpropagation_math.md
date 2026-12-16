# Backpropagation Math — Derivation and Gradient Check

This document derives every gradient used in our code. Files: `src/training/loss.py`, `src/training/backpropagation.py`, `src/layers/linear.py`, `src/layers/activations.py`, `src/utils/gradient_check.py`.

## 1. The goal

We have a loss $L$ that depends on every weight and bias. Gradient descent needs:

$$\frac{\partial L}{\partial W^{(\ell)}} \quad \text{and} \quad \frac{\partial L}{\partial b^{(\ell)}} \quad \text{for every layer } \ell$$

**Backpropagation** is the chain rule applied from the output back to the input. Each layer receives the gradient from the layer after it ("upstream gradient") and converts it into gradients for its own parameters and for the layer before it.

## 2. Notation

For layer $\ell$:

- Input $X^{(\ell-1)} \in \mathbb{R}^{B \times n_{\ell-1}}$ (batch $B$)
- Linear output (pre-activation) $Z^{(\ell)} = X^{(\ell-1)} W^{(\ell)} + b^{(\ell)}$
- Activation output $X^{(\ell)} = f(Z^{(\ell)})$
- Upstream gradient $\delta^{(\ell)} = \frac{\partial L}{\partial Z^{(\ell)}}$

The last layer produces logits $Z^{(L)}$. Softmax + cross-entropy turns them into the loss.

## 3. Gradient of softmax + cross-entropy

For one sample with true class $y$:
$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad L = -\log p_y$$

Derivation (last layer):

$$\frac{\partial L}{\partial z_k} = p_k - \mathbf{1}[k = y]$$

For a batch of size $B$, average:

$$\frac{\partial L}{\partial Z} = \frac{1}{B}\left(P - \text{onehot}(y)\right)$$

This is `dlogits` in `src/training/loss.py`. Note: the softmax Jacobian and the log cancel out, which is why the result is so simple.

## 4. Linear layer backward

Forward: $Z = X W + b$.

Given $dZ = \frac{\partial L}{\partial Z}$:

**Gradient for the input** (passed to the previous layer):

$$\frac{\partial L}{\partial X} = dZ \cdot W^T$$

For one element: $\frac{\partial L}{\partial X_{ik}} = \sum_j \frac{\partial L}{\partial Z_{ij}} W_{kj}$.

**Gradient for the weights:**

$$\frac{\partial L}{\partial W} = X^T \cdot dZ$$

For one element: $\frac{\partial L}{\partial W_{kj}} = \sum_i X_{ik} \frac{\partial L}{\partial Z_{ij}}$.

**Gradient for the bias:**

$$\frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial Z_{ij}}$$

(sum over the batch).

Code (`src/layers/linear.py`):

```python
self.dW = self.X.T @ dout
self.db = dout.sum(axis=0)
return dout @ self.W.T
```

The layer must save its input $X$ during forward for this.

## 5. Activation backward

If $X = f(Z)$, then

$$\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial X} \odot f'(Z)$$

where $\odot$ is element-wise product.

| Activation | $f(z)$ | $f'(z)$ |
|---|---|---|
| ReLU | $\max(0, z)$ | 1 if $z > 0$, else 0 |
| Sigmoid | $\sigma(z)$ | $\sigma(z)(1 - \sigma(z))$ |
| Tanh | $\tanh(z)$ | $1 - \tanh^2(z)$ |

ReLU stores a boolean mask from forward; sigmoid and tanh store their output and reuse it.

## 6. L2 regularization gradient

The total loss is

$$L_{\text{total}} = L + \frac{\lambda}{2}\sum_{\ell} \sum W^{(\ell)\,2}$$

Gradient for weights:

$$\frac{\partial L_{\text{total}}}{\partial W^{(\ell)}} = \frac{\partial L}{\partial W^{(\ell)}} + \lambda W^{(\ell)}$$

No term for biases. In `src/training/backpropagation.py`:

```python
d = layer.backward(d)
if reg > 0:
    layer.dW += reg * layer.W
```

## 7. Full backward algorithm

Given `dlogits` from the loss:

```
d = dlogits
for layer in reversed(net.layers):
    if layer is Linear:
        d = layer.backward(d)       # dX for previous layer, dW and db stored
        layer.dW += reg * layer.W   # L2
    else:                           # activation
        d = layer.backward(d)       # multiply by f'(z)
```

Cost: same order as the forward pass, because each step is one matrix multiply.

## 8. Checking with numerical gradients

Analytical gradients can have bugs (wrong transpose, wrong sign, missing factor). We check them with **centered finite differences**.

For a scalar parameter $\theta$ and a tiny perturbation $\varepsilon$:

$$g_{\text{num}} = \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon} \approx \frac{\partial L}{\partial \theta}$$

Why centered: the error is $O(\varepsilon^2)$ instead of $O(\varepsilon)$ for one-sided differences.

Relative error:

$$\text{rel} = \frac{|g_{\text{num}} - g_{\text{ana}}|}{\max(|g_{\text{num}}| + |g_{\text{ana}}|, 10^{-8})}$$

Rule of thumb: $\text{rel} < 10^{-6}$ means correct. We use $\varepsilon = 10^{-5}$ and a small network `(10, 8, 3)` with 4 samples and $\lambda = 0.01$.

Why a small network: finite differences need 2 forward passes per parameter. On the full network with 109k parameters that is too slow.

### Results (`src/utils/gradient_check.py`)

| Activation | Max relative error |
|---|---|
| ReLU | 3.05e-08 |
| Sigmoid | 1.50e-08 |
| Tanh | 1.67e-09 |

All values are far below $10^{-6}$, so every analytical gradient is right.

## 9. Common mistakes this check catches

- Using $W$ instead of $W^T$ in `dX`
- Forgetting to divide `dlogits` by the batch size
- Adding L2 to the bias
- Wrong ReLU mask (using the post-activation value)
- Forgetting to save $X$ in forward (using the wrong batch)
