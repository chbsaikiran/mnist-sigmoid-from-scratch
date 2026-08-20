"""
mnist_loader.py
----------------
Downloads the raw MNIST idx-ubyte files (the original binary format, not a
pytorch/tensorflow dataset object) and parses them by hand into numpy
arrays. No ML framework is involved anywhere in this file -- just plain
byte-level parsing of the IDX file format, described at
http://yann.lecun.com/exdb/mnist/

Each idx file has a header of big-endian 32-bit integers followed by raw
unsigned-byte pixel/label data, which we read straight out of the gzip
stream with the `struct` module.
"""

import gzip
import os
import struct
import urllib.request

import numpy as np

# Google's public mirror of the original Yann LeCun MNIST files.
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Shared with pytorch/mnist_loader_torch.py: one data/ cache at the repo
# root, one level up from this file's own folder (scratch/).
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _download(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        url = BASE_URL + filename
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, path)
    return path


def _read_idx_images(path):
    """Parse an idx3-ubyte(.gz) file of images into a (N, rows*cols) array."""
    with gzip.open(path, "rb") as f:
        magic, n_images, n_rows, n_cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad magic number {magic} in image file {path}")
        buf = f.read(n_images * n_rows * n_cols)
        data = np.frombuffer(buf, dtype=np.uint8)
        data = data.reshape(n_images, n_rows * n_cols)
    return data


def _read_idx_labels(path):
    """Parse an idx1-ubyte(.gz) file of labels into a (N,) array."""
    with gzip.open(path, "rb") as f:
        magic, n_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad magic number {magic} in label file {path}")
        buf = f.read(n_labels)
        labels = np.frombuffer(buf, dtype=np.uint8)
    return labels


def _one_hot(labels, num_classes=10):
    """(N,) integer labels -> (N, num_classes) one-hot vectors."""
    one_hot = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return one_hot


def load_mnist(normalize=True, one_hot=True, validation_size=10000):
    """
    Downloads (if necessary) and loads MNIST, returning three splits:

        (X_train, y_train), (X_val, y_val), (X_test, y_test)

    X arrays have shape (N, 784), scaled to [0, 1] when normalize=True.
    y arrays are one-hot (N, 10) when one_hot=True, else integer labels (N,).

    The last `validation_size` examples of the 60,000-example training set
    are held out as a validation split, matching the classic MNIST
    train/val/test convention (e.g. Nielsen's "Neural Networks and Deep
    Learning").
    """
    train_images_path = _download(FILES["train_images"])
    train_labels_path = _download(FILES["train_labels"])
    test_images_path = _download(FILES["test_images"])
    test_labels_path = _download(FILES["test_labels"])

    X_train_full = _read_idx_images(train_images_path).astype(np.float64)
    y_train_full = _read_idx_labels(train_labels_path).astype(np.int64)
    X_test = _read_idx_images(test_images_path).astype(np.float64)
    y_test = _read_idx_labels(test_labels_path).astype(np.int64)

    if normalize:
        X_train_full /= 255.0
        X_test /= 255.0

    if validation_size > 0:
        X_val = X_train_full[-validation_size:]
        y_val = y_train_full[-validation_size:]
        X_train = X_train_full[:-validation_size]
        y_train = y_train_full[:-validation_size]
    else:
        X_train, y_train = X_train_full, y_train_full
        X_val, y_val = np.empty((0, 784)), np.empty((0,), dtype=np.int64)

    if one_hot:
        y_train, y_val, y_test = _one_hot(y_train), _one_hot(y_val), _one_hot(y_test)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


if __name__ == "__main__":
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_mnist()
    print("Train:", X_train.shape, y_train.shape)
    print("Val:  ", X_val.shape, y_val.shape)
    print("Test: ", X_test.shape, y_test.shape)
    print("Pixel range:", X_train.min(), "-", X_train.max())
