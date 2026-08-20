# Backpropagation, Step by Step — With Exact Tensor Shapes

This walks through the forward pass and backward pass exactly as
implemented in [network.py](network.py), with the **exact tensor shape**
at every single step. All shapes below are for the network actually used
in training:

```
sizes       = [784, 100, 10]     # input, hidden, output
batch_size  = 32                 # mini_batch_size in train.py
```

These are not illustrative/rounded shapes — they were printed straight
from the running code:

```
Weights: [(100, 784), (10, 100)]
Biases:  [(100, 1), (10, 1)]
activations: [(784, 32), (100, 32), (10, 32)]
zs:          [(100, 32), (10, 32)]
nabla_b:     [(100, 1), (10, 1)]
nabla_w:     [(100, 784), (10, 100)]
```

## 1. Notation

- Layer `0` = input, layer `1` = hidden, layer `2` = output. `L = 2` (the last layer).
- `n_l` = number of neurons in layer `l`: `n_0=784, n_1=100, n_2=10`.
- `m` = mini-batch size = 32.
- Each example is a **column**. A batch of `m` examples is a matrix of shape `(n_l, m)` — layer `l`'s activation for every example, side by side as columns. This column-per-example layout is why `W @ a` works directly on a whole batch at once.
- `W^l` : weights feeding **into** layer `l`, shape `(n_l, n_{l-1})`.
- `b^l` : biases of layer `l`, shape `(n_l, 1)` (broadcasts across the `m` columns).
- `z^l` : weighted input of layer `l`, shape `(n_l, m)`.
- `a^l` : activation of layer `l`, shape `(n_l, m)`. `a^0 = X` (the input batch itself).
- `Y`   : one-hot targets for the batch, shape `(n_L, m) = (10, 32)`.
- `σ(z) = 1/(1+e^{-z})`, applied elementwise.

## 2. Forward pass — shape by shape

Implemented in [network.py:76-93](network.py#L76-L93) (`_forward_batch`).

| Step | Equation | Shapes involved | Result shape |
|---|---|---|---|
| Input | `a^0 = X` | — | **(784, 32)** |
| Layer 1 weighted input | `z^1 = W^1 · a^0 + b^1` | `(100,784)·(784,32) + (100,1)` | **(100, 32)** |
| Layer 1 activation | `a^1 = σ(z^1)` | elementwise on `(100,32)` | **(100, 32)** |
| Layer 2 (output) weighted input | `z^2 = W^2 · a^1 + b^2` | `(10,100)·(100,32) + (10,1)` | **(10, 32)** |
| Layer 2 (output) activation | `a^2 = σ(z^2)` | elementwise on `(10,32)` | **(10, 32)** ← network's prediction |

Two things to notice about the shapes:
- `b^l` has shape `(n_l, 1)` but gets added to a `(n_l, 32)` matrix — numpy **broadcasts** the same bias vector across all 32 example-columns. Every example in the batch is added the exact same bias.
- The matrix multiply `W^l · a^(l-1)` — `(n_l, n_{l-1})·(n_{l-1}, m)` — computes the weighted input for **all 32 examples in one shot**; there's no Python loop over examples.

Everything computed here — every `z^l` and `a^l`, for every layer, for all 32 examples — is **cached** (returned as the `activations` and `zs` lists) because the backward pass needs it.

## 3. Cost function

Cross-entropy, summed over the 10 output neurons, averaged over the `m` examples in the batch:

```
C = -(1/m) * Σ_examples Σ_j [ y_j·ln(a²_j) + (1-y_j)·ln(1-a²_j) ]
```

`C` is a single scalar — shape `()`. This is what [cross_entropy_loss](network.py#L184-L189) computes; it's used only for monitoring, not inside `backprop` itself (see previous answer — the gradient math below never actually forms this scalar).

## 4. Backward pass — the four equations, shape by shape

Implemented in [network.py:105-142](network.py#L105-L142) (`backprop`). Backprop pairs cross-entropy cost with a sigmoid output layer, which is why `delta^L` below has no `σ'(z^L)` factor (it cancels out algebraically) — this avoids learning-slowdown from a saturated output.

### BP1 — output layer error

```
delta^2 = a^2 - Y
```
`(10,32) - (10,32)` → **delta^2: (10, 32)**  — one 10-dim error vector per example, 32 examples.

### BP3 & BP4 — output layer gradients (from delta^2)

```
dC/db^2 = (1/m) * Σ_examples delta^2        →  average each row of delta^2 across the 32 columns
dC/dW^2 = (1/m) * delta^2 · (a^1)^T
```

| | Equation | Shapes | Result |
|---|---|---|---|
| `nabla_b^2` | `sum(delta^2, axis=1) / 32` | `(10,32)` → sum over columns | **(10, 1)** — matches `b^2`'s shape exactly |
| `nabla_w^2` | `delta^2 · (a^1)^T / 32` | `(10,32)·(32,100)` | **(10, 100)** — matches `W^2`'s shape exactly |

*(The matmul `delta^2 · (a^1)^T` sums the outer product `delta_i·a_i^T` over all 32 examples automatically — see the previous answer for why this is equivalent to per-example backprop, just vectorized.)*

### BP2 — propagate the error back to the hidden layer

```
delta^1 = (W^2)^T · delta^2  ⊙  σ'(z^1)
```

| Piece | Shapes | Result |
|---|---|---|
| `(W^2)^T · delta^2` | `(100,10)·(10,32)` | `(100, 32)` |
| `σ'(z^1)` | elementwise on `(100,32)` | `(100, 32)` |
| `⊙` (elementwise multiply) | `(100,32) ⊙ (100,32)` | **delta^1: (100, 32)** |

### BP3 & BP4 — hidden layer gradients (from delta^1)

```
dC/db^1 = (1/m) * Σ_examples delta^1
dC/dW^1 = (1/m) * delta^1 · (a^0)^T
```

| | Equation | Shapes | Result |
|---|---|---|---|
| `nabla_b^1` | `sum(delta^1, axis=1) / 32` | `(100,32)` → sum over columns | **(100, 1)** — matches `b^1`'s shape exactly |
| `nabla_w^1` | `delta^1 · (a^0)^T / 32` | `(100,32)·(32,784)` | **(100, 784)** — matches `W^1`'s shape exactly |

Note `a^0` here is just `X`, the original input batch — this is why the input activations had to be cached too.

## 5. Full shape trace, forward then backward

```
FORWARD  (m = 32 examples flow left → right)
  X = a^0 : (784, 32)
       │  W^1(100,784)·a^0 + b^1(100,1)
       ▼
  z^1 : (100, 32)  ──σ──▶  a^1 : (100, 32)
       │  W^2(10,100)·a^1 + b^2(10,1)
       ▼
  z^2 : (10, 32)   ──σ──▶  a^2 : (10, 32)   ← prediction
                                 │
                          compare to Y : (10, 32)

BACKWARD  (error flows right → left)
  delta^2 = a^2 - Y                          : (10, 32)
     │                     ├─▶ nabla_b^2 = mean_cols(delta^2)        : (10, 1)
     │                     └─▶ nabla_w^2 = delta^2 · (a^1)^T / 32    : (10, 100)
     │  (W^2)^T(100,10)·delta^2(10,32) ⊙ σ'(z^1)(100,32)
     ▼
  delta^1                                    : (100, 32)
                          ├─▶ nabla_b^1 = mean_cols(delta^1)         : (100, 1)
                          └─▶ nabla_w^1 = delta^1 · (a^0)^T / 32     : (100, 784)
```

## 6. Every gradient has the same shape as the parameter it updates

This is what makes gradient descent's update step ([network.py:148-151](network.py#L148-L151)) valid — you can subtract the gradient straight off the parameter, entry for entry:

```python
self.weights = [W - lr * dW for W, dW in zip(self.weights, nabla_w)]
self.biases  = [b - lr * db for b, db in zip(self.biases, nabla_b)]
```

| Parameter | Shape | Gradient | Shape |
|---|---|---|---|
| `W^1` | (100, 784) | `nabla_w^1` | (100, 784) |
| `b^1` | (100, 1) | `nabla_b^1` | (100, 1) |
| `W^2` | (10, 100) | `nabla_w^2` | (10, 100) |
| `b^2` | (10, 1) | `nabla_b^2` | (10, 1) |

Note that **`m` (the batch size) never appears in the parameter shapes or gradient shapes** — it only appears in the intermediate `z`/`a`/`delta` tensors. Averaging over `axis=1` (the batch axis) at the `nabla_b`/`nabla_w` step is exactly what collapses the `32`-wide batch dimension back down to a single per-parameter gradient, matched in shape to `W` and `b` themselves.

## 7. General formulas (for any architecture / batch size)

For a network with sizes `[n_0, n_1, ..., n_L]` and batch size `m`:

| Tensor | Shape |
|---|---|
| `W^l` | `(n_l, n_{l-1})` |
| `b^l` | `(n_l, 1)` |
| `a^l`, `z^l` | `(n_l, m)` |
| `delta^l` | `(n_l, m)` |
| `nabla_w^l` (= `dC/dW^l`) | `(n_l, n_{l-1})` — same as `W^l` |
| `nabla_b^l` (= `dC/db^l`) | `(n_l, 1)` — same as `b^l` |
