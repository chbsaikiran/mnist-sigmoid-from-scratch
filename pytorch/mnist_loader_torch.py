"""
mnist_loader_torch.py
----------------------
PyTorch-idiomatic wrapper around mnist_loader.py.

The actual MNIST download and byte-level IDX-file parsing is unchanged and
still lives in mnist_loader.py -- no framework is involved there, it's the
same handwritten struct/gzip parsing used by the from-scratch version.

This file only converts the resulting numpy arrays into torch Tensors and
wraps them in TensorDataset/DataLoader, PyTorch's standard batching
mechanism -- replacing the manual `X[:, start:end]` slicing loop that
network.py's sgd() does by hand.
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

# mnist_loader.py (the raw IDX download/parsing, no framework involved)
# lives in ../scratch/, reused here rather than duplicated.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scratch"))
from mnist_loader import load_mnist  # noqa: E402


def load_mnist_torch(batch_size=32, validation_size=10000, seed=0):
    """
    Returns:
        train_loader, val_loader, test_loader : DataLoaders yielding
            (X, Y) batches, X of shape (batch, 784), Y one-hot (batch, 10).
        (X_val, Y_val), (X_test, Y_test) : full tensors, handy for
            whole-split accuracy without iterating a loader.
    """
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_mnist(
        normalize=True, one_hot=True, validation_size=validation_size
    )

    def to_tensors(X, Y):
        return torch.from_numpy(X).float(), torch.from_numpy(Y).float()

    X_train, Y_train = to_tensors(X_train, y_train)
    X_val, Y_val = to_tensors(X_val, y_val)
    X_test, Y_test = to_tensors(X_test, y_test)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train, Y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=1024, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=1024, shuffle=False)

    return train_loader, val_loader, test_loader, (X_val, Y_val), (X_test, Y_test)


if __name__ == "__main__":
    train_loader, val_loader, test_loader, (X_val, Y_val), (X_test, Y_test) = load_mnist_torch()
    Xb, Yb = next(iter(train_loader))
    print("One training batch:", Xb.shape, Yb.shape)
    print("Val set:", X_val.shape, Y_val.shape)
    print("Test set:", X_test.shape, Y_test.shape)
