# ANN Theory — Artificial Neural Networks from Scratch

This document explains the theory behind our ANN code. Each formula maps to a file in `src/`.

## 1. Neuron and layer

A fully connected layer (`src/layers/linear.py`) maps a batch of inputs $X \in \mathbb{R}^{B \times n_{\text{in}}}$ to outputs in $\mathbb{R}^{B \times n_{\text{out}}}$:

$$Z = XW + b$$

- $W \in \mathbb{R}^{n_{\text{in}} \times n_{\text{out}}}$: weights (learnable)
- $b \in \mathbb{R}^{n_{\text{out}}}$: bias (learnable)
- Each output neuron $j$ computes $z_j = \sum_i x_i W_{ij} + b_j$, a weighted sum plus a shift.

In a multi-layer network we stack layers and put a **non-linear activation** between them. Without activation, many linear layers collapse into one linear layer.

Our network (`src/models/neural_network.py`):

```
784 -> Linear(128) -> ReLU -> Linear(64) -> ReLU -> Linear(10) -> logits
```

- 784 inputs (28×28 pixels)
- 10 outputs (one score per digit)
- Total neurons: 784 + 128 + 64 + 10 = 986
- Parameters: 784·128 + 128 + 128·64 + 64 + 64·10 + 10 = 109,386

## 2. Activation functions (`src/layers/activations.py`)

| Name | Formula | Derivative | Note |
|---|---|---|---|
| ReLU | $\max(0, x)$ | 1 if $x>0$, else 0 | Fast, no vanishing gradient for positive inputs |
| Sigmoid | $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x)) \le 0.25$ | Saturates, gradient vanishes |
| Tanh | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $1-\tanh^2(x)$ | Zero-centered, still saturates |

**Why ReLU:** its derivative is 1 on the positive half, so gradients keep their size through layers. Sigmoid's derivative is at most 0.25, so after a few layers the gradient becomes tiny (vanishing gradient). Our experiment confirmed ReLU gives the best accuracy.

## 3. Softmax and cross-entropy (`src/training/loss.py`)

### Softmax

Turns logits $z \in \mathbb{R}^{10}$ into probabilities:

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

We subtract the max before exponentiating to avoid overflow: $p_k = \frac{e^{z_k - m}}{\sum_j e^{z_j - m}}$.

### Cross-entropy loss

For a sample with true label $y$:

$$L = -\log p_y$$

For a batch of $B$ samples we average:

$$L = -\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}$$

### Why this loss

Cross-entropy measures how far the predicted distribution is from the true one. With softmax it gives a clean gradient:

$$\frac{\partial L}{\partial z_i} = \frac{1}{B}(p_i - \text{onehot}(y_i))$$

If the prediction is wrong, the gradient pushes the wrong class down and the true class up.

## 4. L2 regularization

We add a penalty to the loss:

$$L_{\text{total}} = L + \frac{\lambda}{2}\sum W^2$$

Its gradient is $\lambda W$, added to `dW`. It shrinks large weights, makes the function smoother, and reduces overfitting. Biases are not regularized. Our chosen value is $\lambda = 10^{-3}$.

## 5. Optimization (`src/training/optimizers.py`)

Training minimizes the loss by gradient descent. For a parameter $\theta$ with gradient $g$ and learning rate $\eta$:

- **SGD:** $\theta \leftarrow \theta - \eta g$
- **Momentum:** $v \leftarrow \mu v - \eta g$, then $\theta \leftarrow \theta + v$
- **Nesterov:** like Momentum but with a look-ahead correction
- **Adam:** keeps running averages $m$ of $g$ and $v$ of $g^2$, bias-corrects them, then $\theta \leftarrow \theta - \eta \hat{m}/(\sqrt{\hat{v}}+\varepsilon)$

**Mini-batch:** each step uses a small batch (128 samples), not the whole dataset. This is cheaper and adds helpful noise.

**Chosen:** Adam, $\eta = 0.001$, batch 128. In our comparison Adam had the lowest validation loss and converged fastest.

## 6. Weight initialization (`src/utils/initialization.py`)

If inputs have variance 1, then $XW$ has variance about $n_{\text{in}} \cdot \text{Var}(W)$. So the weight scale must depend on layer width:

| Method | Std of $W$ | Result |
|---|---|---|
| zero | 0 | Symmetry never breaks: all hidden units stay identical, no learning |
| small | 0.01 | Activations shrink layer by layer |
| Xavier/Glorot | $\sqrt{2/(n_{\text{in}}+n_{\text{out}})}$ | Keeps variance stable across layers |
| He | $\sqrt{2/n_{\text{in}}}$ | Designed for ReLU |

**Chosen:** Xavier, which had the best validation accuracy in our experiment.

## 7. Training and evaluation pipeline

```
load MNIST -> split train/val -> normalize (train stats only)
-> initialize -> forward -> loss -> backward -> optimizer step
-> repeat over batches and epochs -> evaluate on val
-> final: evaluate on test (kept unseen until the end)
```

- **Accuracy** = correct predictions / total
- **Confusion matrix** = counts of true class vs predicted class
- **Precision** = TP / (TP + FP), **Recall** = TP / (TP + FN)

## 8. Overfitting and the generalization gap

- **Training error** is measured on the data the model learns from.
- **Validation/test error** is measured on unseen data.
- A large gap (train much better than val) means overfitting: the model memorizes details.
- Controls: L2 regularization, more data, early stopping, simpler model.

In the final model, train accuracy is about 0.99 and validation is about 0.97, so the gap is small.

## 9. Results summary

| Model | Test accuracy |
|---|---|
| Linear classifier baseline | 0.9220 |
| ANN 784-128-64-10, ReLU, Xavier, Adam, L2 1e-3 | **0.9698** |
