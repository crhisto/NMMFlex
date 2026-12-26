"""Regression tests: partial W scaling, gamma weighting, the default B when
Z and X have different numbers of columns, and starting values that stay
unchanged."""

import numpy as np
import pandas as pd
import pytest

from NMMFlex import ops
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


def test_unknown_columns_of_w_keep_the_units_of_x_by_default():
    # X is exact and the start is the answer, so nothing may move.
    p = _problem()
    h = p['h'] / p['h'].sum(axis=0)
    mask = np.ones(p['w'].shape, dtype=bool)
    mask[:, 2] = False
    result = _run(dict(p, x=p['w'] @ h, h=h), gamma=1.0,
                  proportion_constraint_h=True,
                  partial_w_fixed=pd.DataFrame(np.where(mask, p['w'], 0.0)),
                  w_mask_fixed=pd.DataFrame(mask))
    np.testing.assert_allclose(result.w, p['w'], rtol=1e-9)
    np.testing.assert_allclose(result.h, h, rtol=1e-9)


# -- gamma ------------------------------------------------------------------

def test_scaling_all_three_weights_together_changes_nothing():
    # gamma, alpha and beta are relative weights, so (0.5, 0.4, 0.3)
    # must give the same factors as (1, 0.8, 0.6).
    p = _problem()
    half = _run(p, gamma=0.5, alpha=0.4, beta=0.3)
    full = _run(p, gamma=1.0, alpha=0.8, beta=0.6)
    for name in 'whab':
        np.testing.assert_allclose(getattr(half, name),
                                   getattr(full, name), rtol=1e-9)


@pytest.mark.parametrize('gamma', [0.05, 5.0])
def test_each_update_lowers_the_weighted_total(gamma):
    # Updating W or H alone can only lower gamma * D(X) + alpha * D(Y) +
    # beta * D(Z) when gamma weights the update as well.
    p, alpha, beta = _problem(), 0.8, 0.6
    x, y, z, w, h, a, b = (p[n] for n in 'xyzwhab')

    def total():
        return (gamma * ops.calculate_divergence(x, w @ h).sum()
                + alpha * ops.calculate_divergence(y, a @ h).sum()
                + beta * ops.calculate_divergence(z, w @ b).sum())

    totals = [total()]
    for _ in range(30):
        w = ops.calculate_w_new_alpha_beta(x, w @ h, w, h, beta=beta, z=z,
                                           z_hat=w @ b, b=b, gamma=gamma)
        totals.append(total())
        h = ops.calculate_h_new_alpha_beta(x, w @ h, w, h, alpha=alpha, y=y,
                                           y_hat=a @ h, a=a, gamma=gamma)
        totals.append(total())
    assert np.all(np.diff(totals) <= 1e-12)


def test_gamma_zero_ignores_x():
    p = _problem()
    other = dict(p, x=p['x'][::-1] * 3.0)
    one = _run(p, gamma=0.0, alpha=1.0, beta=1.0)
    two = _run(other, gamma=0.0, alpha=1.0, beta=1.0)
    for name in 'whab':
        np.testing.assert_allclose(getattr(one, name), getattr(two, name))


def test_gamma_zero_leaves_a_factor_with_no_data_unchanged():
    # With gamma = beta = 0 nothing informs W, so it must keep its values.
    p = _problem()
    result = _run(p, gamma=0.0, alpha=1.0)
    np.testing.assert_allclose(result.w, p['w'])


def test_gamma_with_sparse_input():
    p = _problem()
    p['x'][0, 0] = 0.0
    half = _run(p, gamma=0.5, alpha=0.4, beta=0.3)
    full = _run(p, gamma=1.0, alpha=0.8, beta=0.6)
    np.testing.assert_allclose(half.w, full.w, rtol=1e-9)
    np.testing.assert_allclose(half.h, full.h, rtol=1e-9)


def test_gamma_on_the_torch_backend():
    pytest.importorskip('torch')
    p = _problem()
    settings = dict(gamma=0.3, alpha=0.8, beta=0.6)
    torch_result = _run(p, backend='torch', **settings)
    numpy_result = _run(p, **settings)
    np.testing.assert_allclose(torch_result.w, numpy_result.w, rtol=1e-6)
    np.testing.assert_allclose(torch_result.h, numpy_result.h, rtol=1e-6)


def test_gamma_defaults_to_one_in_ops():
    p = _problem()
    x_hat = p['w'] @ p['h']
    np.testing.assert_array_equal(
        ops.calculate_w_new_alpha_beta(p['x'], x_hat, p['w'], p['h']),
        ops.calculate_w_new_alpha_beta(p['x'], x_hat, p['w'], p['h'],
                                       gamma=1.0))


# -- default B --------------------------------------------------------------

def test_default_b_has_the_columns_of_z():
    result = _run(_problem(j=9, m=5), gamma=1.0, beta=0.5,
                  initialized_b=None)
    assert result.b.shape == (3, 5)
    assert np.isfinite(result.b.values).all()


# -- starting values ---------------------------------------------------------

@pytest.mark.parametrize('name', ['w', 'h'])
def test_known_values_do_not_change_the_given_starting_values(name):
    # Matrices that come from R are read-only, so writing to them fails.
    p = _problem()
    start = p[name].copy()
    start.flags.writeable = False
    known = np.full(start.shape, 0.5)
    mask = np.arange(start.size).reshape(start.shape) % 3 == 0
    result = _run(p, gamma=1.0, alpha=0.8, beta=0.6, **{
        f'initialized_{name}': start,
        f'partial_{name}_fixed': pd.DataFrame(known),
        f'{name}_mask_fixed': pd.DataFrame(mask)})
    np.testing.assert_array_equal(getattr(result, name).values[mask], 0.5)
    np.testing.assert_array_equal(start, p[name])
