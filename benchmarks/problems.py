"""The benchmark problems, written as raw 64-bit floats, row by row."""

import gzip
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'NMMFlexPy' / 'tests' / 'data'
LAB = Path(__file__).resolve().parent / 'data' / \
    'GSE19830_series_matrix.txt.gz'

# name: (I, J, N, M, k, alpha, beta, share of zeros in X, iterations)
SIMULATED = {
    'small': (500, 50, 0, 0, 4, 0.0, 0.0, 0.0, 200),
    'medium': (5000, 200, 0, 0, 8, 0.0, 0.0, 0.0, 50),
    'medium_zeros': (5000, 200, 0, 0, 8, 0.0, 0.0, 0.3, 50),
    'medium_x_y_z': (5000, 200, 2000, 50, 8, 0.5, 0.5, 0.0, 50),
    'large': (20000, 300, 0, 0, 10, 0.0, 0.0, 0.0, 20),
}
SPEED = [*SIMULATED, 'tumors_x_y']


def simulated(name):
    i, j, n, m, k, alpha, beta, zeros, iterations = SIMULATED[name]
    rng = np.random.default_rng(1)

    def positive(rows, cols):
        return rng.uniform(0.05, 1.0, (rows, cols))

    def noisy(product):
        return product * rng.uniform(0.9, 1.1, product.shape)

    w, h = positive(i, k), positive(k, j)
    h /= h.sum(axis=0)
    x = noisy(w @ h)
    x[rng.uniform(size=x.shape) < zeros] = 0.0
    matrices = {'x': x, 'w': positive(i, k), 'h': positive(k, j)}
    if alpha:
        matrices['y'] = noisy(positive(n, k) @ h)
        matrices['a'] = positive(n, k)
    if beta:
        matrices['z'] = noisy(w @ positive(k, m))
        matrices['b'] = positive(k, m)
    return matrices, dict(alpha=alpha, beta=beta, iterations=iterations)


def exact(iterations):
    """X = W·H without noise and with W given, so there is one right H.
    Returns it as well."""
    rng = np.random.default_rng(1)
    w = rng.uniform(0.05, 1.0, (5000, 8))
    h = rng.dirichlet(np.full(8, 2.0), 200).T
    start = rng.uniform(0.05, 1.0, h.shape)
    return {'x': w @ h, 'fixed_w': w, 'w': w, 'h': start}, \
        dict(iterations=iterations), h


def full_model(noise, iterations=1000):
    """X = W·H, Y = A·H and Z = W·B with nothing given, so all four factors
    have to be found from the three matrices. Half of the rows of W and A
    belong to a single component and some columns of H are almost pure;
    otherwise other factors would fit as well. Returns the factors too."""
    rng = np.random.default_rng(1)

    def profiles(rows, k=4):
        profile = rng.uniform(0.05, 1.0, (rows, k))
        own = np.arange(rows // 2)
        profile[own] = 0.0
        profile[own, own % k] = rng.uniform(0.2, 1.0, len(own))
        return profile

    def noisy(product):
        return product * rng.uniform(1 - noise, 1 + noise, product.shape)

    truth = {'w': profiles(300), 'h': rng.dirichlet(np.full(4, 0.3), 100).T,
             'a': profiles(200), 'b': rng.uniform(0.05, 1.0, (4, 40))}
    matrices = {'x': noisy(truth['w'] @ truth['h']),
                'y': noisy(truth['a'] @ truth['h']),
                'z': noisy(truth['w'] @ truth['b'])}
    for name, factor in truth.items():
        matrices[name] = rng.uniform(0.05, 1.0, factor.shape)
    return matrices, dict(alpha=1.0, beta=1.0, iterations=iterations), truth


def _read_csv(name):
    import pandas as pd
    return pd.read_csv(DATA / name, index_col=0)


def tumors():
    """Methylation (500 x 300) of 300 tumors, from the test data of
    the Python package, and the proportions (4 x 300) in it. Those are what
    EDec, another method, estimated from this same methylation. They are not
    measured, so they cannot prove that a result is right."""
    x = _read_csv('meth_bulk_samples.filtered.markers.CpGs.500.csv')
    edec = _read_csv('expected.proportions.edec.markers.GpGs.500.csv').T
    return x, edec[x.columns].clip(lower=0)


def cell_profiles(x, proportions):
    """The methylation of each cell type that fits the tumors best."""
    from scipy.optimize import nnls
    w = [nnls(proportions.to_numpy().T, row)[0] for row in x.to_numpy()]
    return np.clip(w, 1e-6, 1.0)


def tumors_x_y():
    """The tumors with their gene expression (20466 x 300) as Y."""
    x, _ = tumors()
    y = _read_csv('gene_exp_mixtures.csv')[x.columns]
    rng = np.random.default_rng(1)
    matrices = {'x': x.to_numpy(), 'y': y.to_numpy(),
                'w': rng.uniform(size=(len(x), 4)),
                'h': rng.uniform(size=(4, x.shape[1])),
                'a': rng.uniform(size=(len(y), 4))}
    return matrices, dict(alpha=1e-6, iterations=20)


def _given_w(x, w, **settings):
    start = np.random.default_rng(2).uniform(0.05, 1.0,
                                             (w.shape[1], x.shape[1]))
    return {'x': x, 'fixed_w': w, 'w': w, 'h': start}, settings


def cell_mixtures(noise, iterations=1000):
    """200 mixtures of the cell profiles of the tumors, in proportions drawn
    here and therefore known. Each value of X is off by up to `noise`.
    Returns the proportions as well."""
    x, edec = tumors()
    w = cell_profiles(x, edec)
    rng = np.random.default_rng(1)
    truth = rng.dirichlet(np.ones(4), 200).T
    x = w @ truth * rng.uniform(1 - noise, 1 + noise, (len(w), 200))
    return *_given_w(x, w, iterations=iterations), truth


def tumors_held_out(iterations, proportions=1):
    """Every second tumor, solved with the cell profiles of the others.
    Returns the proportions EDec found for them as well."""
    x, edec = tumors()
    w = cell_profiles(x.iloc[:, ::2], edec.iloc[:, ::2])
    return *_given_w(x.to_numpy()[:, 1::2], w, iterations=iterations,
                     proportions=proportions), edec.to_numpy()[:, 1::2]


def _lab():
    """Rat liver, brain and lung, mixed in a lab in 11 known proportions,
    three times each (GSE19830). The file holds the log2 expression of 31099
    probes. Returns the mixtures, the mean of the three pure samples of each
    tissue and the proportions."""
    lines = gzip.decompress(LAB.read_bytes()).decode().splitlines()
    names = next(line for line in lines
                 if line.startswith('!Sample_source_name_ch1'))
    truth = np.array([re.findall(r'([\d.]+) %', name)
                      for name in names.split('\t')[1:]], dtype=float).T / 100
    table = [line.split('\t')[1:] for line in lines
             if line and not line.startswith('!')]
    x = 2 ** np.array(table[1:], dtype=float)
    pure = truth.max(axis=0) == 1
    w = np.array([x[:, tissue == 1].mean(axis=1) for tissue in truth]).T
    return x[:, ~pure], w, truth[:, ~pure]


def lab_mixtures(w_given, iterations=300):
    """The lab mixtures as X. W comes from the pure samples or, without it,
    is estimated as well. Returns the proportions too."""
    x, w, truth = _lab()
    matrices, settings = _given_w(x, w, iterations=iterations)
    if not w_given:
        del matrices['fixed_w']
        matrices['w'] = x.mean() * np.random.default_rng(1).uniform(
            0.05, 1.0, w.shape)
    return matrices, settings, truth


def lab_x_y_z():
    """The lab mixtures as three matrices that share factors: X and Y hold
    different probes of the same 22 mixtures, and Z the probes of X in the
    other 11. Returns the factors too."""
    x, w, truth = _lab()
    z = np.arange(x.shape[1]) % 3 == 2
    return (dict(x=x[::2, ~z], y=x[1::2, ~z], z=x[::2, z]),
            dict(w=w[::2], h=truth[:, ~z], a=w[1::2], b=truth[:, z]))


def cells_x_y_z(noise=0.1):
    """Simulated mixtures of the four cell types of the tumors, in known
    proportions: methylation (X) and expression (Y) of 200 samples, and the
    methylation of 50 others (Z). Returns the factors too."""
    x, edec = tumors()
    y = _read_csv('gene_exp_mixtures.csv')[x.columns].iloc[::20]
    y = y.div(y.max(axis=1), axis=0)
    rng = np.random.default_rng(1)
    truth = dict(w=cell_profiles(x, edec), a=cell_profiles(y, edec),
                 h=rng.dirichlet(np.ones(4), 200).T,
                 b=rng.dirichlet(np.ones(4), 50).T)

    def noisy(product):
        return product * rng.uniform(1 - noise, 1 + noise, product.shape)

    return (dict(x=noisy(truth['w'] @ truth['h']),
                 y=noisy(truth['a'] @ truth['h']),
                 z=noisy(truth['w'] @ truth['b'])), truth)


# What is known beforehand in the partial problems.
KNOWN = {'nothing': 'Nothing',
         'w_one': 'W: one cell type',
         'w_all_but_one': 'W: all cell types but one',
         'w_tenth': 'W: 10% of the values',
         'w_all': 'W: all cell types',
         'h_one': 'H: one cell type',
         'h_quarter': 'H: 25% of the values'}


def known(truth, case):
    """The known part of the true W or H, with nan in the rest."""
    name, _, part = case.partition('_')
    if name == 'nothing':
        return {}
    factor = truth[name]
    components = np.arange(len(truth['h']))
    if name == 'h':
        components = components[:, None]
    drawn = np.random.default_rng(3).uniform(size=factor.shape)
    given = {'one': components == 0,
             'all_but_one': components < len(truth['h']) - 1,
             'all': components >= 0,
             'tenth': drawn < 0.1, 'quarter': drawn < 0.25}[part]
    return {'partial_' + name: np.where(given, factor, np.nan)}


def partial(data, truth, case, scale_w, iterations, seed):
    """X, Y and Z with part of W or H given, from a random start."""
    rng = np.random.default_rng(seed)
    start = {name: rng.uniform(0.05, 1.0, truth[name].shape)
             for name in 'whab'}
    start['w'] *= 2 * data['x'].mean()
    start['a'] *= 2 * data['y'].mean()
    return {**data, **known(truth, case), **start}, \
        dict(alpha=1.0, beta=1.0, iterations=iterations, scale_w=scale_w)


SCALES = ['partial', 'complete', 'just_unknown', None]


def write(folder, matrices, iterations, alpha=0.0, beta=0.0, proportions=1,
          scale_w='partial'):
    """`partial_w` and `partial_h` hold the known values of W and H, with nan
    in the cells to estimate."""
    for old in folder.glob('*'):
        old.unlink()
    for name, matrix in matrices.items():
        np.asarray(matrix).astype('<f8').tofile(folder / f'{name}.bin')
    i, j = matrices['x'].shape
    n = len(matrices['y']) if 'y' in matrices else 0
    m = matrices['z'].shape[1] if 'z' in matrices else 0
    k = matrices['w'].shape[1]
    (folder / 'problem.txt').write_text(
        f'{i} {j} {n} {m} {k} {alpha} {beta} {iterations} {proportions} '
        f'{SCALES.index(scale_w)}\n')


def read(folder):
    """Returns the matrices by name, k and the other settings."""
    values = (folder / 'problem.txt').read_text().split()
    i, j, n, m, k = map(int, values[:5])
    shapes = dict(x=(i, j), y=(n, j), z=(i, m), fixed_w=(i, k),
                  partial_w=(i, k), partial_h=(k, j),
                  w=(i, k), h=(k, j), a=(n, k), b=(k, m))
    matrices = {name: np.fromfile(folder / f'{name}.bin', '<f8').reshape(shape)
                for name, shape in shapes.items()
                if (folder / f'{name}.bin').exists()}
    return matrices, k, dict(
        alpha=float(values[5]), beta=float(values[6]),
        max_iterations=int(values[7]),
        proportion_constraint_h=values[8] == '1',
        scale_w_unfixed_col=SCALES[int(values[9])])
