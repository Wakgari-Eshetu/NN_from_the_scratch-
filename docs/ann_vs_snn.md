# ANN vs SNN — Comparison

This document compares our Artificial Neural Network (ANN) with the Spiking Neural Network (SNN) from `notebooks/10_ann_vs_snn_comparison.ipynb`.

## 1. Side-by-side comparison

| Aspect | ANN (ours) | SNN (ours) |
|---|---|---|
| Input representation | Static pixels: 784 real numbers, centered and normalized | Spikes over time: T × 784 binary events, rate-coded from pixels (0..1) |
| Neuron model | Stateless: $a = f(Wx + b)$ | Stateful LIF: membrane potential $V$ with leak β, threshold θ, reset |
| State | None between samples | $V$ persists across time steps inside one forward pass |
| Computation | One matrix multiply per layer | Repeated matrix multiplies over T time steps, with threshold and reset |
| Non-linearity | Smooth (ReLU, sigmoid, tanh) with derivatives | Discontinuous step function (spike) |
| Output / class score | Softmax probabilities from logits | Spike counts over time (rate readout) × W2 |
| Training | Exact backpropagation through layers | BPTT through time + surrogate gradients |
| Optimizer | Adam (lr 0.001), batch 128 | Plain SGD (lr 0.1), batch 128 |
| Parameters | 109,386 for 784-128-64-10 | 784·64 + 64·10 = 50,816 for 784-64-10 |
| Data used | 50,000 train, 8 epochs | 5,000 train, 5 epochs |
| Test accuracy | **0.9698** (10,000 images) | about **0.86** (1,000 images) |

## 2. Concept mapping

The SNN reuses the same ideas as our ANN, with one extra dimension: time.

| ANN piece (file) | SNN counterpart (notebook 10) |
|---|---|
| Linear layer `Z = XW + b` | Input current `spikes[t] @ W1`, then LIF update |
| ReLU/sigmoid/tanh | Threshold + reset (binary spike) |
| Softmax + cross-entropy on logits | Softmax + cross-entropy on spike-count readout |
| Backward pass (`backpropagation.py`) | BPTT loop backward over t = T-1 … 0 |
| Activation derivative `f'(z)` | Surrogate derivative `1/(1+α|V−θ|)²` |
| L2 + Adam updates | Plain SGD updates on `W1`, `W2` |

## 3. Where the difference comes from

### Input
- An ANN sees a full image at once. Every pixel is a number.
- An SNN sees a stream of spikes. Information is in the **spike count** (rate), and it must be repeated over T = 10 steps. This uses sparse, time-based signals.

### Neuron
- Our ANN neurons have no state. The same input always gives the same output.
- Our LIF neurons have memory. $V$ integrates, leaks by β, fires at θ, and resets. The same input spike can cause a different result depending on the past.

### Forward pass
- ANN: one forward pass.
- SNN: T small forward passes. Each is one matmul plus cheap element-wise operations, so it is not very expensive, but it is more sequential.

### Class score
- ANN: softmax over logits gives a probability for each class.
- SNN: the class score is how many spikes each output class accumulated. Higher count = higher confidence.

### Backward pass
- ANN: all functions are smooth, so standard chain rule gives exact gradients.
- SNN: the spike is a step function with zero derivative almost everywhere. Training uses a **surrogate gradient** in backward and **BPTT** through time. The gradient is an approximation, not exact.

## 4. Why our ANN scores higher here

- Trained on 10× more data (50,000 vs 5,000).
- Adam optimizer on smooth gradients, which converges fast.
- More parameters (109,386 vs 50,816).
- SNN loss is noisy because of random Poisson encoding.
- SNN gradient is a surrogate, so the update direction is approximate.

This does not mean SNNs are "worse". It means that in this small, simple setting the ANN is easier to train.

## 5. Where SNNs win in practice

- **Energy**: spikes are sparse and cheap to transmit and process; event-driven hardware only works when spikes arrive.
- **Latency**: temporal coding can classify with a few spikes early in time, no need to finish all steps.
- **Sensor match**: event cameras and cochlear sensors produce spikes directly; no conversion needed.
- **Temporal data**: the membrane state is a natural memory for sequences and time series.
- **Fewer parameters**: no biases and dense multiplies only when spikes occur.

## 6. Practical notes from our implementation

- Spike encoding: `(rng.random((T, B, 784)) < X).astype(np.float32)`.
- LIF update per step: `m = beta * prev + spikes[t] @ W1`, `s = (m >= theta)`, `prev = m - theta * s`.
- `beta = exp(-dt/tau)` with `tau = 2`, `dt = 1`, so `beta ≈ 0.6065`; `theta = 1.0`.
- Surrogate derivative: `sg = 1 / (1 + alpha * |m - theta|) ** 2`, with `alpha = 2`.
- BPTT backward loop:

```python
dR_next = np.zeros((B, n_hid), dtype=np.float32)
for t in reversed(range(T)):
    dM = dS * sg[t] + dR_next * (1.0 - theta * sg[t])
    dW1 += spikes[t].T @ dM
    dR_next = beta * dM
```

- The demo runs in about 11 seconds on CPU for 5 epochs.

## 7. One-line summary

An ANN computes with **numbers** and one pass. An SNN computes with **events over time** and has memory. The math of layers and loss is shared. The difference is that SNNs need encoders, time steps, surrogate gradients and BPTT. Our ANN reaches 0.97 test accuracy; our small SNN reaches about 0.86 with 10× less data.
