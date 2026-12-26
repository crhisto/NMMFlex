"""Regression tests: partial W scaling, and the default B when Z and X
have different numbers of columns."""

import numpy as np
import pandas as pd
import pytest

from NMMFlex.factorization import factorization


def _rms(v):
    return np.sqrt(np.mean(v ** 2))


def _problem(seed=0, i=12, j=9, m=5, n=7, k=3):
    rng = np.random.default_rng(seed)

    def r(*shape):
        return rng.uniform(0.1, 1.0, shape)

    return dict(x=r(i, j), y=r(n, j), z=r(i, m),
                w=r(i, k), h=r(k, j), a=r(n, k), b=r(k, m))


def _run(p, *, gamma, alpha=0.0, beta=0.0, iterations=30, **kwargs):
    params = dict(proportion_constraint_h=False, delta_threshold=1e-300,
                  initialized_w=p['w'].copy(), initialized_h=p['h'].copy(),
                  initialized_a=p['a'].copy(), initialized_b=p['b'].copy(),
                  verbose=False)
    params.update(kwargs)
    model = factorization(backend=params.pop('backend', 'numpy'))
    return model.run_deconvolution_multiple(
        x_matrix=pd.DataFrame(p['x']), y_matrix=pd.DataFrame(p['y']),
        z_matrix=pd.DataFrame(p['z']), k=p['w'].shape[1],
        gamma=gamma, alpha=alpha, beta=beta, max_iterations=iterations,
        **params)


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


# -- default B --------------------------------------------------------------

def test_default_b_has_the_columns_of_z():
    result = _run(_problem(j=9, m=5), gamma=1.0, beta=0.5,
                  initialized_b=None)
    assert result.b.shape == (3, 5)
    assert np.isfinite(result.b.values).all()
