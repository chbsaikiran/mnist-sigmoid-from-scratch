"""
network.py
----------
A fully-connected feedforward neural network of *sigmoid neurons*, with the
forward pass, the backward pass (backpropagation), and mini-batch gradient
descent all implemented by hand using nothing but numpy for array/matrix
arithmetic. No autograd, no torch, no tensorflow, no sklearn estimators --
every gradient below is derived and coded explicitly.

Network math
------------
Layer sizes are given as e.g. [784, 30, 10]: a 784-pixel input, one hidden
layer of 30 sigmoid neurons, and a 10-neuron sigmoid output layer (one
output per digit class).

For each layer l = 1..L (layer 0 is the input, not counted as a "layer"):

    Forward pass, per example x:
        z^l = W^l . a^(l-1) + b^l        (weighted input)
        a^l = sigmoid(z^l)               (activation of every neuron)
    with a^0 = x.

    Cost (cross-entropy, summed over output neurons, averaged over a batch):
        C = -1/n * sum_x sum_j [ y_j*ln(a^L_j) + (1-y_j)*ln(1-a^L_j) ]

    Backward pass (backpropagation), four equations:
        delta^L       = a^L - y                                  (BP1, cross-entropy + sigmoid)
        delta^l       = (W^(l+1)^T . delta^(l+1)) * sigmoid'(z^l) (BP2)
        dC/db^l       = delta^l                                  (BP3)
        dC/dW^l       = delta^l . a^(l-1)^T                      (BP4)

Using cross-entropy cost with sigmoid output neurons makes delta^L simplify
to (a^L - y) with no sigmoid'(z^L) factor, which avoids the "learning
slowdown" a saturated sigmoid output causes under quadratic cost -- this is
the same derivation as in Nielsen's "Neural Networks and Deep Learning",
chapter 3, and we implement it directly rather than importing it.
"""

import numpy as np


def sigmoid(z):
    """Elementwise sigmoid, numerically stabilized against overflow."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """Derivative of the sigmoid, sigma'(z) = sigma(z) * (1 - sigma(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


class SigmoidNetwork:
    """A multi-layer network of sigmoid neurons trained by hand-rolled SGD."""

    def __init__(self, sizes, seed=0):
        """
        sizes: list of layer sizes, e.g. [784, 30, 10].

        Weights are initialized ~ N(0, 1/sqrt(n_in)) (Xavier-ish scaling for
        sigmoid units, keeps the weighted input z from saturating neurons
        right from the start) and biases ~ N(0, 1).
        """
        self.num_layers = len(sizes)
        self.sizes = sizes
        rng = np.random.default_rng(seed)
        self.biases = [rng.standard_normal((n, 1)) for n in sizes[1:]]
        self.weights = [
            rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
            for n_in, n_out in zip(sizes[:-1], sizes[1:])
        ]

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def feedforward(self, a):
        """Run a single column vector `a` (shape (n_in, 1)) through the net."""
        for W, b in zip(self.weights, self.biases):
            a = sigmoid(W @ a + b)
        return a

    def _forward_batch(self, X):
        """
        Forward pass over a whole batch at once.

        X has shape (784, batch_size) -- each *column* is one example, which
        is the natural layout for W @ a with W of shape (n_out, n_in).

        Returns:
            activations: list of layer activations a^0..a^L, each (n_l, batch)
            zs:          list of weighted inputs z^1..z^L, each (n_l, batch)
        """
        activation = X
        activations = [X]
        zs = []
        for W, b in zip(self.weights, self.biases):
            z = W @ activation + b            # broadcasts b (n,1) over the batch
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        return activations, zs

    # ------------------------------------------------------------------ #
    # Backward pass (backpropagation)
    # ------------------------------------------------------------------ #
    def backprop(self, X, Y):
        """
        Compute dC/dW and dC/db for every layer, averaged over the batch,
        using backpropagation derived from the chain rule (BP1-BP4 above).

        X: (784, batch_size) inputs.
        Y: (10, batch_size) one-hot targets.

        Returns (nabla_b, nabla_w): lists shaped like self.biases/self.weights.
        """
        batch_size = X.shape[1]
        activations, zs = self._forward_batch(X)

        nabla_b = [np.zeros_like(b) for b in self.biases]
        nabla_w = [np.zeros_like(w) for w in self.weights]

        # --- Output layer error: delta^L = a^L - y  (BP1, cross-entropy) ---
        delta = activations[-1] - Y                      # (n_L, batch)
        nabla_b[-1] = delta.sum(axis=1, keepdims=True) / batch_size
        nabla_w[-1] = (delta @ activations[-2].T) / batch_size

        # --- Propagate the error backward through hidden layers (BP2-BP4) ---
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = (self.weights[-l + 1].T @ delta) * sp        # BP2
            nabla_b[-l] = delta.sum(axis=1, keepdims=True) / batch_size  # BP3
            nabla_w[-l] = (delta @ activations[-l - 1].T) / batch_size   # BP4

        return nabla_b, nabla_w

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def update_mini_batch(self, X, Y, lr):
        """One step of gradient descent on a single mini-batch."""
        nabla_b, nabla_w = self.backprop(X, Y)
        self.weights = [W - lr * dW for W, dW in zip(self.weights, nabla_w)]
        self.biases = [b - lr * db for b, db in zip(self.biases, nabla_b)]

    def sgd(
        self,
        X_train,
        Y_train,
        epochs,
        mini_batch_size,
        lr,
        X_val=None,
        Y_val=None,
        seed=1,
        verbose=True,
    ):
        """
        Train with mini-batch stochastic gradient descent.

        X_train: (784, N) inputs, Y_train: (10, N) one-hot targets.
        X_val/Y_val (optional): held-out set to report accuracy on each epoch.

        Returns a history dict of per-epoch training loss / val accuracy,
        for plotting.
        """
        rng = np.random.default_rng(seed)
        n = X_train.shape[1]
        history = {"train_loss": [], "val_accuracy": []}

        for epoch in range(epochs):
            perm = rng.permutation(n)
            X_shuf, Y_shuf = X_train[:, perm], Y_train[:, perm]

            for start in range(0, n, mini_batch_size):
                end = start + mini_batch_size
                self.update_mini_batch(X_shuf[:, start:end], Y_shuf[:, start:end], lr)

            train_loss = self.cross_entropy_loss(X_train, Y_train)
            history["train_loss"].append(train_loss)

            msg = f"Epoch {epoch + 1:3d}/{epochs}  train_loss={train_loss:.4f}"
            if X_val is not None:
                acc = self.accuracy(X_val, Y_val)
                history["val_accuracy"].append(acc)
                msg += f"  val_accuracy={acc * 100:.2f}%"
            if verbose:
                print(msg)

        return history

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def cross_entropy_loss(self, X, Y):
        """Mean cross-entropy loss over a batch, matching the cost used in backprop."""
        activations, _ = self._forward_batch(X)
        a = np.clip(activations[-1], 1e-12, 1 - 1e-12)  # avoid log(0)
        n = X.shape[1]
        return -np.sum(Y * np.log(a) + (1 - Y) * np.log(1 - a)) / n

    def accuracy(self, X, Y_one_hot):
        """Fraction of examples where argmax(prediction) == argmax(target)."""
        activations, _ = self._forward_batch(X)
        preds = np.argmax(activations[-1], axis=0)
        targets = np.argmax(Y_one_hot, axis=0)
        return np.mean(preds == targets)
