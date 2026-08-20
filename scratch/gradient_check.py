"""
gradient_check.py
------------------
Verifies the hand-derived backprop() gradients against numerical gradients
(finite differences), i.e. proves the from-scratch backward pass is
mathematically correct. This is a standard sanity check for any
hand-rolled neural net -- see Nielsen ch.2 / cs231n's gradient-checking
notes -- reimplemented here from first principles.

For a random small network and a random tiny batch, for every weight and
bias w_i we compare:

    analytic_grad = backprop()'s dC/dw_i
    numeric_grad  = (C(w_i + eps) - C(w_i - eps)) / (2 * eps)

and report the relative error. A correct implementation gives errors on
the order of 1e-7 to 1e-9.
"""

import numpy as np

from network import SigmoidNetwork


def numerical_gradient(net, X, Y, param_list, eps=1e-5):
    """Central-difference numerical gradient for every entry of every array
    in param_list (a list of numpy arrays, e.g. net.weights or net.biases)."""
    grads = [np.zeros_like(p) for p in param_list]
    for p, g in zip(param_list, grads):
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = p[idx]

            p[idx] = orig + eps
            loss_plus = net.cross_entropy_loss(X, Y)

            p[idx] = orig - eps
            loss_minus = net.cross_entropy_loss(X, Y)

            p[idx] = orig
            g[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
    return grads


def relative_error(a, b):
    return np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))


def main():
    rng = np.random.default_rng(42)

    # Small network + tiny batch so finite-difference checking is fast.
    net = SigmoidNetwork([10, 6, 4], seed=0)
    X = rng.standard_normal((10, 5))
    labels = rng.integers(0, 4, size=5)
    Y = np.zeros((4, 5))
    Y[labels, np.arange(5)] = 1.0

    analytic_nb, analytic_nw = net.backprop(X, Y)
    numeric_nb = numerical_gradient(net, X, Y, net.biases)
    numeric_nw = numerical_gradient(net, X, Y, net.weights)

    print("Checking dC/dW per layer:")
    max_err_w = 0.0
    for l, (a, n) in enumerate(zip(analytic_nw, numeric_nw)):
        err = relative_error(a, n).max()
        max_err_w = max(max_err_w, err)
        print(f"  layer {l}: max relative error = {err:.3e}")

    print("Checking dC/db per layer:")
    max_err_b = 0.0
    for l, (a, n) in enumerate(zip(analytic_nb, numeric_nb)):
        err = relative_error(a, n).max()
        max_err_b = max(max_err_b, err)
        print(f"  layer {l}: max relative error = {err:.3e}")

    overall = max(max_err_w, max_err_b)
    print(f"\nOverall max relative error: {overall:.3e}")
    if overall < 1e-6:
        print("PASS: backprop gradients match numerical gradients.")
    else:
        print("FAIL: gradients disagree, check backprop() implementation.")


if __name__ == "__main__":
    main()
