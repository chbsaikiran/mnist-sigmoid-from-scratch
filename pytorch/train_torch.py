"""
train_torch.py
---------------
Trains the PyTorch version of the sigmoid network (network_torch.py) on
MNIST. Same architecture, cost function, learning rate, batch size, and
epoch count as ../scratch/train.py, so the two are directly comparable --
the only difference is *how* the gradients and weight updates are computed:

    ../scratch/network.py, train.py    network_torch.py, train_torch.py
    --------------------------------    ----------------------------------
    backprop() hand-derived             loss.backward() -- torch.autograd
    W -= lr * dW by hand                optimizer.step() -- torch.optim.SGD

Usage:
    python train_torch.py [--epochs 30] [--batch-size 32] [--lr 3.0] [--hidden 100]
"""

import argparse
import os
import time

import torch

from mnist_loader_torch import load_mnist_torch
from network_torch import SigmoidNetworkTorch


def parse_args():
    p = argparse.ArgumentParser(description="Train the PyTorch sigmoid MLP on MNIST")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3.0, help="learning rate")
    p.add_argument("--hidden", type=int, nargs="+", default=[100], help="hidden layer sizes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot", action="store_true", help="save loss/accuracy curves to a PNG")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


@torch.no_grad()
def accuracy(model, X, Y, device):
    model.eval()
    preds = model(X.to(device)).argmax(dim=1)
    targets = Y.to(device).argmax(dim=1)
    return (preds == targets).float().mean().item()


def main():
    args = parse_args()
    device = torch.device(args.device)

    print("Loading MNIST (downloads once via mnist_loader.py, cached in ./data)...")
    train_loader, val_loader, test_loader, (X_val, Y_val), (X_test, Y_test) = load_mnist_torch(
        batch_size=args.batch_size, seed=args.seed
    )

    sizes = [784, *args.hidden, 10]
    print(f"Network architecture: {sizes}")
    model = SigmoidNetworkTorch(sizes, seed=args.seed).to(device)

    # Cross-entropy over sigmoid outputs, summed over classes and averaged
    # over the batch -- exactly the cost function C in BACKPROP.md:
    #   C = -(1/m) * sum_examples sum_j [y_j*ln(a_j) + (1-y_j)*ln(1-a_j)]
    criterion = torch.nn.BCELoss(reduction="sum")
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_accuracy": []}
    print(f"Training: epochs={args.epochs} batch_size={args.batch_size} lr={args.lr}")
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)

            optimizer.zero_grad()  # clear gradients from the previous mini-batch
            output = model(X_batch)  # forward pass
            loss = criterion(output, Y_batch) / X_batch.size(0)
            loss.backward()  # backward pass -- autograd computes dC/dW, dC/db
            optimizer.step()  # W -= lr * dW, b -= lr * db, done by the optimizer

        # End-of-epoch diagnostics only (not used for any gradient), same
        # role as the train_loss/val_accuracy printed by network.py's sgd().
        model.eval()
        train_loss, n = 0.0, 0
        with torch.no_grad():
            for X_batch, Y_batch in train_loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
                out = model(X_batch)
                train_loss += criterion(out, Y_batch).item()
                n += X_batch.size(0)
        train_loss /= n
        val_acc = accuracy(model, X_val, Y_val, device)

        history["train_loss"].append(train_loss)
        history["val_accuracy"].append(val_acc)
        print(
            f"Epoch {epoch + 1:3d}/{args.epochs}  train_loss={train_loss:.4f}  "
            f"val_accuracy={val_acc * 100:.2f}%"
        )

    elapsed = time.time() - t0
    print(f"Training finished in {elapsed:.1f}s")

    test_acc = accuracy(model, X_test, Y_test, device)
    print(f"Final test accuracy: {test_acc * 100:.2f}%")

    if args.plot:
        plot_history(history, test_acc)


def plot_history(history, test_acc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(history["train_loss"], color="tab:red")
    ax1.set_title("Training loss (cross-entropy)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")

    ax2.plot(np.array(history["val_accuracy"]) * 100, color="tab:blue")
    ax2.set_title(f"Validation accuracy (test={test_acc * 100:.2f}%)")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy (%)")

    fig.tight_layout()
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "training_curves_torch.png"
    )
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
