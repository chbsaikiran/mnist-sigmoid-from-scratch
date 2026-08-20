"""
network_torch.py
-----------------
The same sigmoid-neuron feedforward network as network.py, this time built
with torch.nn and trained with torch.autograd.

What's identical to the from-scratch version (network.py / BACKPROP.md):
    - Architecture: same layer sizes, e.g. [784, 100, 10].
    - Forward pass math, layer by layer:
          z^l = W^l @ a^(l-1) + b^l
          a^l = sigmoid(z^l)
      for *every* layer including the output layer -- a sigmoid output,
      not softmax -- so this stays a like-for-like comparison.
    - Weight/bias init scale: N(0, 1/sqrt(n_in)) for weights, N(0,1) for
      biases -- same as SigmoidNetwork.__init__ in network.py, instead of
      PyTorch's default init, so both versions start from a comparable
      place.

What PyTorch now does *for* us (this is the whole point of this file):
    - The backward pass: instead of the hand-derived backprop() (BP1-BP4)
      in network.py, torch.autograd builds a computation graph during the
      forward pass and computes dC/dW, dC/db for every parameter
      automatically when you call loss.backward(). See train_torch.py.
    - The weight update: torch.optim.SGD does `param -= lr * param.grad`
      for us, replacing the manual update in network.py's
      update_mini_batch().
"""

import torch
import torch.nn as nn


class SigmoidNetworkTorch(nn.Module):
    def __init__(self, sizes, seed=0):
        """
        sizes: list of layer sizes, e.g. [784, 100, 10].

        nn.Linear(n_in, n_out) internally holds:
            weight: (n_out, n_in)  -- same shape as W^l in network.py
            bias:   (n_out,)       -- same shape as b^l in network.py (flattened)
        """
        super().__init__()
        torch.manual_seed(seed)
        self.sizes = sizes

        self.layers = nn.ModuleList(
            nn.Linear(n_in, n_out) for n_in, n_out in zip(sizes[:-1], sizes[1:])
        )
        for layer in self.layers:
            n_in = layer.in_features
            nn.init.normal_(layer.weight, mean=0.0, std=1.0 / n_in**0.5)
            nn.init.normal_(layer.bias, mean=0.0, std=1.0)

    def forward(self, x):
        """
        Forward pass, explicit and layer-by-layer -- exactly the z^l/a^l
        equations from BACKPROP.md.

        x: (batch_size, n_in). Note PyTorch's convention is
        rows-as-examples (the opposite of the (n_in, batch) column
        convention used in network.py); nn.Linear computes
        `a @ W^T + b` internally, which is mathematically the same
        per-example computation as `W @ a + b` in network.py, just with
        the batch axis transposed.
        """
        a = x
        for layer in self.layers:
            z = layer(a)  # z = a @ W^T + b   (== W @ a + b per example)
            a = torch.sigmoid(z)  # sigmoid neuron activation, every layer
        return a
