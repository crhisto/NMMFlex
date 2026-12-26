"""Write cases.txt: small problems and the answers of the Python library.

The Go and Rust tests must reproduce these answers. Run this again after
a change that is meant to alter the results of the Python library:

    PYTHONPATH=NMMFlexPy/src python reference_cases/generate.py

Format: matrices before the first case are shared by every case, and a
case can replace them. `partial_w` and `partial_h` hold the known values,
with nan where the cell has to be estimated.
"""

import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from NMMFlex.factorization import factorization

CASES_FILE = Path(__file__).with_name('cases.txt')
COUPLED = dict(alpha=0.8, beta=0.6)


def shared_matrices():
    rng = np.random.default_rng(2013)
    i, j, n, m, k = 8, 6, 5, 4, 3
    shapes = dict(x=(i, j), y=(n, j), z=(i, m),
                  w=(i, k), h=(k, j), a=(n, k), b=(k, m))
    return {name: rng.uniform(0.1, 1.0, shape)
            for name, shape in shapes.items()}


def _with(matrix, cells):
    out = matrix.copy()
    for cell, value in cells.items():
        out[cell] = value
    return out


def _known(matrix, known):
    return np.where(known, matrix, np.nan)


def cases(m):
    """(name, settings, matrices that replace or extend the shared ones)"""
    full_w = np.zeros(m['w'].shape, dtype=bool)
    full_w[:, :2] = True
    semi_w = full_w.copy()
    semi_w[[1, 4], 0] = False
    semi_w[[2, 5, 6], 1] = False
    rows_h = np.zeros(m['h'].shape, dtype=bool)
    rows_h[0] = True
    cells_h = np.zeros(m['h'].shape, dtype=bool)
    cells_h[0, :3] = cells_h[2, 4] = True
    known_h = m['h'] / m['h'].sum(axis=0)
    zeros = dict(x=_with(m['x'], {(0, 0): 0.0, (3, 2): 0.0, (5, 5): np.nan}),
                 y=_with(m['y'], {(1, 1): 0.0}),
                 z=_with(m['z'], {(2, 3): np.nan, (7, 0): 0.0}))
    semi = dict(partial_w=_known(m['w'], semi_w))
    return [
        ('x_only', {}, {}),
        ('x_y', dict(alpha=0.8), {}),
        ('x_z', dict(beta=0.6), {}),
        ('x_y_z', COUPLED, {}),
        ('gamma', dict(COUPLED, gamma=0.3), {}),
        ('gamma_zero', dict(COUPLED, gamma=0.0), {}),
        ('gamma_zero_without_z', dict(alpha=0.8, gamma=0.0), {}),
        ('zeros_and_missing_values', COUPLED, zeros),
        ('h_without_proportions', dict(COUPLED, proportions_h=0), {}),
        ('stops_at_threshold', dict(COUPLED, delta_threshold=1e-2,
                                    max_iterations=500), {}),
        ('fixed_w', {}, dict(fixed_w=m['w'])),
        ('fixed_h', COUPLED, dict(fixed_h=known_h)),
        ('fixed_a_and_b', COUPLED, dict(fixed_a=m['a'], fixed_b=m['b'])),
        ('partial_w_whole_columns', {},
         dict(partial_w=_known(m['w'], full_w))),
        ('partial_w_scale_partial', COUPLED, semi),
        ('partial_w_scale_complete', dict(scale_w='complete'), semi),
        ('partial_w_scale_just_unknown', dict(scale_w='just_unknown'), semi),
        ('partial_w_scale_none', dict(scale_w='none'), semi),
        ('partial_h_row', COUPLED, dict(partial_h=_known(known_h, rows_h))),
        ('partial_h_cells_every_3', dict(partial_every=3),
         dict(partial_h=_known(known_h, cells_h))),
        ('regularized_w', dict(COUPLED, alpha_regularizer_w=0.05), {}),
        ('constraint_sigmoid', dict(COUPLED, constraint_w='sigmoid',
                                    constraint_a='sigmoid'), {}),
        ('constraint_power', dict(COUPLED, constraint_w='power',
                                  constraint_w_value=0.7,
                                  constraint_a='power',
                                  constraint_a_value=1.5), {}),
        ('constraint_exp', dict(COUPLED, constraint_w='exp',
                                constraint_a='exp'), {}),
        ('constraint_zero_one', dict(COUPLED, constraint_w='zero_one',
                                     constraint_a='zero_one'), {}),
    ]


def solve(settings, m):
    """Run the Python library on one case and return its answers."""
    s = dict(gamma=1.0, alpha=0.0, beta=0.0, proportions_h=1,
             delta_threshold=1e-300, max_iterations=25, scale_w='partial',
             partial_every=1, alpha_regularizer_w=0.0)
    s.update(settings)
    kwargs = {}
    for name in 'whab':
        kwargs['initialized_' + name] = m[name].copy()
        if 'fixed_' + name in m:
            kwargs['fixed_' + name] = pd.DataFrame(m['fixed_' + name])
    for name in 'wh':
        if 'partial_' + name in m:
            known = m['partial_' + name]
            kwargs[f'partial_{name}_fixed'] = pd.DataFrame(np.nan_to_num(known))
            kwargs[f'{name}_mask_fixed'] = pd.DataFrame(~np.isnan(known))
    for name in 'wa':
        kwargs['constraint_type_' + name] = s.get('constraint_' + name)
        kwargs['constraint_value_' + name] = s.get(f'constraint_{name}_value')
    with contextlib.redirect_stdout(io.StringIO()):
        r = factorization().run_deconvolution_multiple(
            x_matrix=pd.DataFrame(m['x']), y_matrix=pd.DataFrame(m['y']),
            z_matrix=pd.DataFrame(m['z']), k=m['w'].shape[1],
            gamma=s['gamma'], alpha=s['alpha'], beta=s['beta'],
            delta_threshold=s['delta_threshold'],
            max_iterations=s['max_iterations'],
            proportion_constraint_h=bool(s['proportions_h']),
            alpha_regularizer_w=s['alpha_regularizer_w'],
            scale_w_unfixed_col=(None if s['scale_w'] == 'none'
                                 else s['scale_w']),
            batches_partial_fixed=s['partial_every'],
            verbose=False, **kwargs)
    # The Python library reports a fixed A or B as zeros, so leave those out.
    names = ['w', 'h']
    names += ['a'] * (s['alpha'] != 0 and 'fixed_a' not in m)
    names += ['b'] * (s['beta'] != 0 and 'fixed_b' not in m)
    answers = {'want_' + n: getattr(r, n).to_numpy() for n in names}
    if s['gamma'] != 0:
        answers['want_x_hat'] = r.x_hat.to_numpy()
    return s, answers, r.iterations, r.divergence_value


def _format_matrix(name, matrix):
    rows = [' '.join(repr(float(v)) for v in row) for row in matrix]
    return [f'matrix {name} {matrix.shape[0]} {matrix.shape[1]}', *rows]


def build():
    shared = shared_matrices()
    lines = ['# Written by generate.py. Do not edit by hand.']
    for name, matrix in shared.items():
        lines += _format_matrix(name, matrix)
    for name, settings, extra in cases(shared):
        used, answers, iterations, divergence = solve(settings,
                                                      {**shared, **extra})
        lines.append('case ' + name)
        lines += [f'set {key} {value}' for key, value in used.items()]
        lines += [f'set want_iterations {iterations}',
                  f'set want_divergence {float(divergence)!r}']
        for key, matrix in {**extra, **answers}.items():
            lines += _format_matrix(key, matrix)
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    CASES_FILE.write_text(build())
