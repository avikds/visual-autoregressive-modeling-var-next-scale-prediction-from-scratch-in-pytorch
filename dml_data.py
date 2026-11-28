"""
Minimal MNIST data loader for the VAR project.

Public API:
    data = load("mnist")
    data.x_train, data.y_train, data.x_test, data.y_test

The loader downloads the four original MNIST IDX gzip files on first use,
caches them locally, and returns NumPy arrays. Only NumPy and the Python
standard library are required.

Optional:
    Set DML_DATA_DIR to choose the dataset cache directory.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import struct
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_BASE_URLS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

_FILES = {
    "train_images": (
        "train-images-idx3-ubyte.gz",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    ),
    "train_labels": (
        "train-labels-idx1-ubyte.gz",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "test_images": (
        "t10k-images-idx3-ubyte.gz",
        "9fb629c4189551a2d022fa330f9573f3",
    ),
    "test_labels": (
        "t10k-labels-idx1-ubyte.gz",
        "ec29112dd5afa0611ce80d1b7f02629c",
    ),
}


def _cache_dir() -> Path:
    """Return the directory used to cache downloaded MNIST files."""
    configured = os.environ.get("DML_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent / "data" / "mnist"


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(filename: str, expected_md5: str, directory: Path) -> Path:
    """Download one MNIST archive, validating it before caching."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename

    if destination.exists() and _md5(destination) == expected_md5:
        return destination

    if destination.exists():
        destination.unlink()

    errors = []
    for base_url in _BASE_URLS:
        url = base_url + filename
        temp_path = None
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "dml-data-mnist-loader/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=directory, delete=False
                ) as temporary:
                    temp_path = Path(temporary.name)
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary.write(chunk)

            if _md5(temp_path) != expected_md5:
                raise RuntimeError(f"Checksum mismatch for {filename}")

            temp_path.replace(destination)
            return destination
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    details = "\n".join(errors)
    raise RuntimeError(
        f"Could not download MNIST file {filename}.\n"
        "Check your internet connection or download the four official "
        f"MNIST .gz files into {directory}.\n{details}"
    )


def _read_images(path: Path) -> np.ndarray:
    """Read an IDX image archive into uint8 array (N, 28, 28)."""
    with gzip.open(path, "rb") as handle:
        header = handle.read(16)
        if len(header) != 16:
            raise ValueError(f"Invalid MNIST image file: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"Invalid image IDX magic number in {path}: {magic}")
        raw = handle.read()

    expected = count * rows * cols
    if len(raw) != expected:
        raise ValueError(
            f"Invalid image data length in {path}: expected {expected}, "
            f"received {len(raw)}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, cols).copy()


def _read_labels(path: Path) -> np.ndarray:
    """Read an IDX label archive into uint8 array (N,)."""
    with gzip.open(path, "rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid MNIST label file: {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Invalid label IDX magic number in {path}: {magic}")
        raw = handle.read()

    if len(raw) != count:
        raise ValueError(
            f"Invalid label data length in {path}: expected {count}, "
            f"received {len(raw)}"
        )
    return np.frombuffer(raw, dtype=np.uint8).copy()


def load(name: str = "mnist"):
    """
    Load a supported dataset.

    Args:
        name: Dataset name. Currently only "mnist" is supported.

    Returns:
        An object with x_train, y_train, x_test, and y_test attributes.
        Images are uint8 arrays shaped (N, 28, 28); labels are uint8
        arrays shaped (N,).
    """
    if not isinstance(name, str) or name.lower() != "mnist":
        raise ValueError(
            f"Unsupported dataset {name!r}. This module currently supports "
            "only load('mnist')."
        )

    directory = _cache_dir()
    paths = {}
    for key, (filename, checksum) in _FILES.items():
        paths[key] = _download(filename, checksum, directory)

    x_train = _read_images(paths["train_images"])
    y_train = _read_labels(paths["train_labels"])
    x_test = _read_images(paths["test_images"])
    y_test = _read_labels(paths["test_labels"])

    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("MNIST image and label counts do not match.")

    return SimpleNamespace(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )


__all__ = ["load"]
