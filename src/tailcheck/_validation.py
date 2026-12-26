"""Input validation shared by the public functions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def is_real_dtype(dtype: np.dtype[Any]) -> bool:
    """True for real numeric dtypes (integers and floats; excludes bool and complex)."""
    return bool(np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating))


def as_float_1d(x: ArrayLike, name: str) -> FloatArray:
    """Return ``x`` as a finite 1-D float64 array or raise ``ValueError``."""
    raw = np.asarray(x)
    if raw.dtype == np.bool_ or (raw.size > 0 and not is_real_dtype(raw.dtype)):
        raise ValueError(f"{name} must contain real numeric values, got dtype {raw.dtype}")
    a = raw.astype(np.float64, copy=False)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def check_alpha(alpha: float, name: str = "alpha") -> float:
    """Validate a probability level in (0, 1)."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number in (0, 1), got {alpha!r}")
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {alpha}")
    return a


def check_int(value: object, name: str, min_value: int | None = None) -> int:
    """Validate an integer parameter (rejecting ``bool`` and floats)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    v = int(value)
    if min_value is not None and v < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {v}")
    return v


def check_seed(seed: object) -> int | None:
    """Validate an optional non-negative integer RNG seed."""
    if seed is None:
        return None
    return check_int(seed, "seed", min_value=0)


def check_same_length(arrays: Sequence[FloatArray], names: Sequence[str]) -> int:
    """Raise unless all arrays have the same length; return that length."""
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        detail = ", ".join(f"{n}={len(a)}" for n, a in zip(names, arrays, strict=True))
        raise ValueError(f"length mismatch: {detail}")
    return lengths.pop()
