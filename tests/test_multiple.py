"""Holm and BH adjustments against statsmodels."""

from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests

from tailcheck.multiple import benjamini_hochberg, holm


def test_against_statsmodels() -> None:
    p = np.random.default_rng(0).uniform(0, 0.2, 50)
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])
    np.testing.assert_allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])


def test_nan_ignored() -> None:
    p = np.array([0.01, np.nan, 0.04])
    np.testing.assert_allclose(holm(p), [0.02, np.nan, 0.04])
    np.testing.assert_allclose(benjamini_hochberg(p), [0.02, np.nan, 0.04])


def test_invalid_pvalues_raise() -> None:
    import pytest

    for bad in ([-0.1, 0.5], [0.2, 1.1], [0.2, np.inf], [0.2, -np.inf]):
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            holm(bad)
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            benjamini_hochberg(bad)
    with pytest.raises(ValueError, match="numeric"):
        holm([True, False])
    with pytest.raises(ValueError, match="numeric"):
        benjamini_hochberg([True, False])
