# MNIST — Sigmoid Neurons, Two Implementations

A feedforward neural network of sigmoid neurons, trained on MNIST, in two
parallel versions, kept in separate folders:

```
MNIST_Training_From_Scratch/
├── data/            # shared MNIST cache (downloaded once, used by both)
├── requirements.txt
├── scratch/         # no PyTorch/TensorFlow — everything hand-derived
└── pytorch/         # same network, backward pass via torch.autograd
```

1. **From scratch** ([scratch/network.py](scratch/network.py)) — no PyTorch,
   TensorFlow, or any autograd/ML framework. Only `numpy` is used, purely as
   a matrix/array library. Every forward pass, every gradient (backprop,
   BP1–BP4), and every weight update is derived and coded by hand.
2. **PyTorch** ([pytorch/network_torch.py](pytorch/network_torch.py)) — the
   same architecture and forward-pass math, but the backward pass is
   computed by `torch.autograd` (`loss.backward()`) and the weight update by
   `torch.optim.SGD`, instead of by hand.

Both share the exact same architecture, cost function, learning rate,
batch size, and MNIST loading logic, so they're a direct, apples-to-apples
comparison of "derive backprop yourself" vs "let a framework's autograd do
it". See [scratch/BACKPROP.md](scratch/BACKPROP.md) for the full
hand-derivation with exact tensor shapes — that's the same math
`pytorch/network_torch.py`'s autograd computes for you automatically.

`pytorch/mnist_loader_torch.py` reuses `scratch/mnist_loader.py`'s
download/parsing code rather than duplicating it (adds `../scratch` to
`sys.path`), and both point at the same top-level `data/` cache, so MNIST
is only ever downloaded once no matter which version you run first.

## Files

| File | Purpose |
|---|---|
| **`scratch/` — from scratch** | |
| [scratch/mnist_loader.py](scratch/mnist_loader.py) | Downloads the raw MNIST IDX-ubyte files and parses the binary format by hand (`struct`/`gzip`), no dataset-loader library. |
| [scratch/network.py](scratch/network.py) | The `SigmoidNetwork` class: sigmoid forward pass, backprop (BP1–BP4), mini-batch SGD — all derived from the chain rule and implemented with plain numpy ops. |
| [scratch/train.py](scratch/train.py) | CLI to train on MNIST and report accuracy; optional loss/accuracy plot. |
| [scratch/gradient_check.py](scratch/gradient_check.py) | Verifies the hand-derived backprop gradients against numerical (finite-difference) gradients. |
| [scratch/BACKPROP.md](scratch/BACKPROP.md) | Full forward/backward derivation with exact tensor shapes at every step. |
| **`pytorch/` — PyTorch** | |
| [pytorch/mnist_loader_torch.py](pytorch/mnist_loader_torch.py) | Wraps `scratch/mnist_loader.py`'s numpy arrays into `torch` Tensors + `DataLoader`s (PyTorch's idiomatic batching). |
| [pytorch/network_torch.py](pytorch/network_torch.py) | `SigmoidNetworkTorch(nn.Module)`: same forward-pass math and init scale as `scratch/network.py`, built with `nn.Linear` + `torch.sigmoid`. |
| [pytorch/train_torch.py](pytorch/train_torch.py) | CLI, mirrors `scratch/train.py`'s options/output, but backward pass is `loss.backward()` and the update is `optimizer.step()`. |

## The math (implemented in [scratch/network.py](scratch/network.py))

Forward pass, layer by layer:
```
z^l = W^l · a^(l-1) + b^l
a^l = sigmoid(z^l) = 1 / (1 + e^-z)
```

Cost: cross-entropy over the sigmoid outputs, averaged over the batch.

Backward pass (backpropagation), derived directly from the chain rule:
```
delta^L = a^L - y                                    # output-layer error
delta^l = (W^(l+1))^T · delta^(l+1)  ⊙  sigmoid'(z^l) # error propagated backward
dC/db^l = delta^l
dC/dW^l = delta^l · (a^(l-1))^T
```
Pairing cross-entropy cost with sigmoid outputs cancels the `sigmoid'(z^L)`
term in `delta^L`, which avoids the learning-slowdown a saturated sigmoid
output otherwise causes.

## Quickstart

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt   # numpy, torch, matplotlib

# From scratch
./.venv/bin/python scratch/gradient_check.py   # sanity-check the hand-derived backprop math
./.venv/bin/python scratch/train.py --epochs 30 --hidden 100 --batch-size 32 --lr 3.0 --plot

# PyTorch
./.venv/bin/python pytorch/train_torch.py --epochs 30 --hidden 100 --batch-size 32 --lr 3.0 --plot
```

Both work equally well run from the repo root (as above) or after `cd`-ing
into their own folder — paths are resolved relative to each script's own
location, not the current working directory.

Both `train.py` and `train_torch.py` take the same options:
- `--epochs` (default 30)
- `--batch-size` (default 32)
- `--lr` learning rate (default 3.0)
- `--hidden` one or more hidden layer sizes, e.g. `--hidden 100 30` for two hidden layers
- `--plot` saves `scratch/training_curves.png` / `pytorch/training_curves_torch.png`

## Results

`[784, 100, 10]` network, 30 epochs, batch size 32, lr 3.0, identical init scale:

| | From scratch (`scratch/train.py`) | PyTorch (`pytorch/train_torch.py`) |
|---|---|---|
| Backward pass | hand-derived `backprop()` | `loss.backward()` (autograd) |
| Weight update | `W -= lr * dW` by hand | `optimizer.step()` |
| Training time | ~8s | ~11s |
| Final test accuracy | **95.71%** | **96.34%** |

Both are fully vectorized batch forward/backward passes — no per-example
Python loop in either. The small accuracy gap is within normal run-to-run
noise for this setup (different RNG streams, `nn.Linear`'s bias-init
default differs slightly, etc.), not a sign one implementation is "more
correct" than the other — see [scratch/gradient_check.py](scratch/gradient_check.py)
for the from-scratch version's correctness proof, and PyTorch's autograd is
independently well-tested.

See [scratch/training_curves.png](scratch/training_curves.png) /
[pytorch/training_curves_torch.png](pytorch/training_curves_torch.png) for
the loss/accuracy curves.

## Correctness check (from-scratch version)

[scratch/gradient_check.py](scratch/gradient_check.py) compares the
analytic backprop gradients against numerical (central-difference)
gradients on a small random network. Max relative error is ~1e-8,
confirming the hand-derived backward pass is implemented correctly.
