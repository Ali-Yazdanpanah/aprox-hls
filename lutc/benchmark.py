"""Real benchmarks, so the numbers can be compared with published work.

Everything measured until now used a synthetic task, which is fine for asking what
*our own* transformations cost but useless for asking whether the result matters. This
module loads the benchmark this subfield actually reports on.

**Jet substructure** (``hls4ml_lhc_jets_hlf``, OpenML 42468) is the most-cited
operating point in LUT-NN work -- LogicNets, PolyLUT, NeuraLUT, PolyLUT-Add and
NeuraLUT-Assemble all report it. 16 high-level jet features, 5 classes
(gluon, quark, W, Z, top), ~830k jets. Published accuracy sits around 72% for the
low-accuracy tier and 75% for the high tier, which is the bar to compare against.

The file is ~250 MB and is **not committed**: it downloads on first use into
``data/`` (gitignored), or wherever ``LUTC_DATA_DIR`` points. Anything that needs it
skips cleanly when it is absent, the same way the EDA-tool tests do, so a checkout
without the data is still fully testable.

**Quantization.** Features are continuous, so they are mapped to ``bits``-wide
unsigned levels before anything else -- a table addresses discrete values. Scaling
uses train-split quantiles rather than min/max, because several of these features have
long tails and a single outlier would otherwise collapse the useful range into one
level.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["JSC_URL", "Benchmark", "data_dir", "jsc_path", "load_jsc", "quantize"]

JSC_URL = "https://openml.org/data/v1/download/21854360/hls4ml_lhc_jets_hlf.arff"
JSC_FILE = "hls4ml_lhc_jets_hlf.arff"
JSC_CLASSES = ("g", "q", "w", "z", "t")


def data_dir() -> Path:
    """Where benchmark data lives. Override with ``LUTC_DATA_DIR``."""
    return Path(os.environ.get("LUTC_DATA_DIR") or "data")


def jsc_path() -> Path:
    return data_dir() / JSC_FILE


def download_jsc(*, force: bool = False) -> Path:
    """Fetch the jet-substructure ARFF if it is not already cached."""
    dest = jsc_path()
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(JSC_URL, dest)  # noqa: S310 - fixed, documented URL
    return dest


@dataclass(frozen=True)
class Benchmark:
    """A quantized, split benchmark: integer feature levels and integer labels."""

    x_train: np.ndarray  # (n, features) uint8 levels
    y_train: np.ndarray  # (n,) class indices
    x_test: np.ndarray
    y_test: np.ndarray
    features: int
    in_bits: int
    classes: int
    name: str

    @property
    def levels(self) -> int:
        return 1 << self.in_bits

    @property
    def majority_rate(self) -> float:
        """Accuracy of always predicting the most common class -- the floor."""
        counts = np.bincount(self.y_test, minlength=self.classes)
        return float(counts.max() / counts.sum())


def _parse_arff(path: Path, classes: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Read a numeric ARFF whose final column is a nominal class label."""
    index = {name: i for i, name in enumerate(classes)}
    rows: list[list[float]] = []
    labels: list[int] = []
    with path.open("r", errors="replace") as handle:
        in_data = False
        for line in handle:
            line = line.strip()
            if not in_data:
                in_data = line.lower().startswith("@data")
                continue
            if not line or line.startswith("%"):
                continue
            *values, label = line.split(",")
            label = label.strip()
            if label not in index:
                continue
            rows.append([float(v) for v in values])
            labels.append(index[label])
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def quantize(
    x_train: np.ndarray, x_other: np.ndarray, *, bits: int, tail: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """Map continuous features onto ``bits``-wide unsigned levels.

    The range comes from train-split quantiles, not min/max: several jet features have
    long tails, and one outlier would otherwise push every real value into a single
    level. Values outside the range clip, which is what the hardware would do anyway.
    """
    lo = np.quantile(x_train, tail, axis=0)
    hi = np.quantile(x_train, 1.0 - tail, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    top = (1 << bits) - 1

    def apply(x: np.ndarray) -> np.ndarray:
        scaled = (x - lo) / span
        return np.clip(np.rint(scaled * top), 0, top).astype(np.uint8)

    return apply(x_train), apply(x_other)


def load_jsc(
    *,
    bits: int = 2,
    train_size: int = 120_000,
    test_size: int = 40_000,
    seed: int = 0,
    download: bool = True,
) -> Benchmark:
    """Load, subsample, split and quantize the jet-substructure benchmark.

    Subsampling is deterministic and only for tractability: the trainer here is NumPy
    SGD, and 830k jets per epoch buys nothing over 120k on a network this small. The
    split is drawn after shuffling, so train and test come from the same distribution.
    """
    path = jsc_path()
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing; call download_jsc() or set LUTC_DATA_DIR")
        path = download_jsc()

    x, y = _parse_arff(path, JSC_CLASSES)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))[: train_size + test_size]
    x, y = x[order], y[order]

    x_tr, y_tr = x[:train_size], y[:train_size]
    x_te, y_te = x[train_size:], y[train_size:]
    q_tr, q_te = quantize(x_tr, x_te, bits=bits)

    return Benchmark(
        x_train=q_tr,
        y_train=y_tr,
        x_test=q_te,
        y_test=y_te,
        features=x.shape[1],
        in_bits=bits,
        classes=len(JSC_CLASSES),
        name="jet-substructure",
    )
