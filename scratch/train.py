"""
train.py
--------
Trains the from-scratch SigmoidNetwork on MNIST and reports test accuracy.

Usage:
    python train.py [--epochs 30] [--batch-size 32] [--lr 3.0] [--hidden 30]
"""

import argparse
import os
import time

import numpy as np

from mnist_loader import load_mnist
from network import SigmoidNetwork


def parse_args():
    p = argparse.ArgumentParser(description="Train a from-scratch sigmoid MLP on MNIST")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3.0, help="learning rate")
    p.add_argument("--hidden", type=int, nargs="+", default=[30], help="hidden layer sizes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", action="store_true", help="save loss/accuracy curves to a PNG")
    return p.parse_args()


def main():
    args = parse_args()

    print("Loading MNIST (downloads once, then cached in ./data)...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_mnist()

    # network.py expects examples as columns: (features, N) / (classes, N)
    X_train, Y_train = X_train.T, y_train.T
    X_val, Y_val = X_val.T, y_val.T
    X_test, Y_test = X_test.T, y_test.T

    sizes = [784, *args.hidden, 10]
    print(f"Network architecture: {sizes}")
    net = SigmoidNetwork(sizes, seed=args.seed)

    print(
        f"Training: epochs={args.epochs} batch_size={args.batch_size} "
        f"lr={args.lr}"
    )
    t0 = time.time()
    history = net.sgd(
        X_train,
        Y_train,
        epochs=args.epochs,
        mini_batch_size=args.batch_size,
        lr=args.lr,
        X_val=X_val,
        Y_val=Y_val,
        seed=args.seed + 1,
    )
    elapsed = time.time() - t0
    print(f"Training finished in {elapsed:.1f}s")

    test_acc = net.accuracy(X_test, Y_test)
    print(f"Final test accuracy: {test_acc * 100:.2f}%")

    if args.plot:
        plot_history(history, test_acc)


def plot_history(history, test_acc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(history["train_loss"], color="tab:red")
    ax1.set_title("Training loss (cross-entropy)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")

    if history["val_accuracy"]:
        ax2.plot(np.array(history["val_accuracy"]) * 100, color="tab:blue")
    ax2.set_title(f"Validation accuracy (test={test_acc * 100:.2f}%)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy (%)")

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_curves.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
