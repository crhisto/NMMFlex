"""Regression tests: partial W scaling."""

import numpy as np
import pandas as pd
import pytest

from NMMFlex.factorization import factorization


def _rms(v):
    return np.sqrt(np.mean(v ** 2))


# -- scale_w_unfixed_col='partial' ------------------------------------------

@pytest.mark.parametrize('open_rows', [
    ([2, 3], [1, 3], []),        # the last known column is fully fixed
    ([2, 3], [1, 3], [0, 2]),
])
def test_partial_scaling_uses_each_columns_own_values(open_rows):
    w = np.random.default_rng(1).uniform(0.1, 1.0, (5, 4))
    mask = np.ones(w.shape, dtype=bool)
    mask[:, 3] = False           # one unknown column
    for column, rows in enumerate(open_rows):
        mask[rows, column] = False

    got = factorization()._reference_scale_w(
        w=w, w_mask_fixed=pd.DataFrame(mask), known_scaled_type='partial')

    expected = w.copy()
    expected[:, 3] = w[:, 3] / _rms(w[:, 3])
    for column, rows in enumerate(open_rows):
        if rows:
            expected[rows, column] = w[rows, column] / _rms(w[rows, column])
    np.testing.assert_allclose(got, expected, rtol=1e-12)
