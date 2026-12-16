# SNN Theory — Spiking Neural Networks

This document covers the SNN background used in `notebooks/10_ann_vs_snn_comparison.ipynb`: spike encoding, the LIF neuron, the RC circuit, and training with surrogate gradients and BPTT.

## 1. What makes a spiking neuron different

An ANN neuron outputs a real number: $a = f(Wx + b)$.

A spiking neuron:
- **Integrates** input over time into a membrane potential $V$.
- **Leaks** charge over time (it forgets old input).
- **Fires** a binary spike ($s = 1$) only when $V$ crosses a threshold $\theta$.
- **Resets** after firing.

So the signal is sparse in time (mostly 0, sometimes 1) and the neuron has memory (state $V$).

## 2. Spike encoding (Tutorial 1)

Images are static real numbers. SNNs need binary events over time. **Rate coding** is the simplest encoder:

At each time step $t = 0 \dots T-1$, for pixel $x \in [0,1]$:

$$s[t] = \begin{cases} 1 & \text{with probability } x \\ 0 & \text{otherwise} \end{cases}$$

- Bright pixel -> fires often
- Dark pixel -> rarely fires
- Total spikes over $T$ steps grows with $x$, so the rate carries the value

Other encoders: temporal coding (time of first spike carries the value) and delta coding (spike when the change is large).

**The 3 S's of SNNs:**
- **Spike-based**: signals are binary events, not continuous values.
- **Sparse**: most neurons are silent most of the time (MNIST is mostly black pixels).
- **Spatio-temporal**: information lives in space (which neurons) and time (when they fire).

## 3. The LIF neuron (Tutorial 2)

### RC circuit model

A LIF neuron is modeled as a resistor $R$ and a capacitor $C$ in parallel, driven by an input current $I(t)$.

- **Capacitor** stores charge: $Q = C V$. Current into it is $C \frac{dV}{dt}$.
- **Resistor** leaks charge: current out is $\frac{V}{R}$.

Kirchhoff's current law:

$$I(t) = C \frac{dV}{dt} + \frac{V}{R}$$

Divide by $C$:

$$\frac{dV}{dt} = -\frac{V}{RC} + \frac{I(t)}{C}$$

The **time constant** is

$$\tau = R C$$

It sets how fast the neuron leaks and forgets. Larger $\tau$ = slower leak = longer memory.

### Exact solution between spikes

If input current is constant, the solution of the differential equation is:

$$V(t) = V(t_0)\,e^{-(t-t_0)/\tau} + I\,R\left(1 - e^{-(t-t_0)/\tau}\right)$$

- First term: the old voltage **decays** with time constant $\tau$.
- Second term: the voltage **grows toward** $I R$.

### Discrete-time update

With a time step $\Delta t$, the decay factor is:

$$\beta = e^{-\Delta t / \tau}$$

and the update at step $t$ is:

$$V[t] = \beta\,V[t-1] + I[t]$$

(If we include the input scale, $I[t] = \Delta t \, x[t] / \tau$; in our notebook code we absorb the scale into the weights, so the formula is simply the one above.)

### Fire and reset

- **Fire:** if $V[t] \ge \theta$, output spike $s[t] = 1$; otherwise $s[t] = 0$.
- **Soft reset:** $V[t] \leftarrow V[t] - \theta$. This keeps the excess above threshold, which carries extra information.
- **Hard reset:** $V[t] \leftarrow 0$. Simpler, used in many models.

In our notebook: $\tau = 2$, $\Delta t = 1$, so $\beta = e^{-0.5} \approx 0.6065$, and $\theta = 1$.

## 4. Feedforward spiking network (Tutorial 3)

```
spikes (T x B x 784) -> Linear W1 -> LIF hidden (64) -> Linear W2 -> class scores
```

- For every time step: input current = spikes[t] · W1, update LIF, fire, reset.
- **Class score** = sum of hidden spikes over time, multiplied by W2 (spike-count readout).
- The digit with the highest score is the prediction.

No softmax is needed for prediction. Softmax cross-entropy is used only for the training loss.

## 5. Why standard backprop fails on spikes (Tutorial 5)

The spike is a step function:

$$s(V) = \begin{cases}1 & V \ge \theta \\ 0 & V < \theta\end{cases}$$

Its derivative is **0 everywhere** and infinite at $\theta$. Through the chain rule, every weight gradient becomes 0, so weights never update.

### Surrogate gradient

Keep the real step function in the **forward** pass, but replace its derivative in the **backward** pass with a smooth function that is non-zero near $\theta$:

$$s'(V) \approx g(V) = \frac{1}{\left(1 + \alpha |V - \theta|\right)^2}$$

- At $V = \theta$: $g = 1$ (largest)
- Away from $\theta$: $g$ drops quickly to 0
- $\alpha$ controls the width

Other choices: sigmoid surrogate, triangular, exponential. The key idea: use a **differentiable approximation** for the gradient, not for the forward output.

### BPTT (Backpropagation Through Time)

The network is unrolled over $T$ time steps. Because $V[t]$ depends on $V[t-1]$, the gradient must flow backward through time.

Forward (pre-spike membrane $M_t$, spike $S_t$, post-reset $R_t$):

$$M_t = \beta R_{t-1} + X_t W_1, \qquad S_t = \mathbf{1}[M_t \ge \theta], \qquad R_t = M_t - \theta S_t$$

Backward from $t = T-1$ to 0:

$$dM_t = dS_t \cdot g(M_t) + dR_{\text{next}} \cdot \left(1 - \theta\, g(M_t)\right)$$
$$dW_1 \mathrel{+}= X_t^T \, dM_t, \qquad dR_{\text{next}} = \beta \, dM_t$$

Here $dR_{\text{next}} = \beta\, dM_{t+1}$ is the gradient passed to the earlier time step. With $T = 1$, this becomes ordinary backpropagation.

## 6. Loss and optimizer for SNNs

- Loss: cross-entropy on the class scores from spike counts.
- Optimizer: SGD or Adam on $W_1, W_2$. Surrogate gradient makes the update a descent step on a **smooth proxy** of the loss, not the exact one.
- Because the encoding is random (Poisson), the loss is noisy. More time steps $T$ reduce the noise.

## 7. Convolutional SNNs (Tutorial 6, brief)

A convolutional SNN replaces the dense `Linear` layers with `Conv2d` layers while keeping LIF neurons and temporal dynamics:

- Shared weights over small spatial patches (fewer parameters, image structure preserved)
- Each conv layer is followed by LIF neuron dynamics over time
- Trained with the same surrogate gradient + BPTT
- Used for event cameras and low-power vision hardware

## 8. Summary of our SNN demo results

| Model | Data | Epochs | Test accuracy |
|---|---|---|---|
| ANN 784-128-64-10 | 50,000 train | 8 | 0.9698 |
| SNN 784-64-10 (surrogate BPTT) | 5,000 train | 5 | about 0.86 |

The SNN learns from spikes using surrogate gradients, even with 10× less data and a simple setup.
