"""The benchmark problems, written as raw 64-bit floats, row by row."""

import numpy as np

# name: (I, J, N, M, k, alpha, beta, share of zeros in X, iterations)
PROBLEMS = {
    'small': (500, 50, 0, 0, 4, 0.0, 0.0, 0.0, 200),
    'medium': (5000, 200, 0, 0, 8, 0.0, 0.0, 0.0, 50),
    'medium_zeros': (5000, 200, 0, 0, 8, 0.0, 0.0, 0.3, 50),
    'medium_x_y_z': (5000, 200, 2000, 50, 8, 0.5, 0.5, 0.0, 50),
    'large': (20000, 300, 0, 0, 10, 0.0, 0.0, 0.0, 20),
}


def write(name, folder):
    i, j, n, m, k, alpha, beta, zeros, iterations = PROBLEMS[name]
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
    for key, matrix in matrices.items():
        matrix.astype('<f8').tofile(folder / f'{key}.bin')
    (folder / 'problem.txt').write_text(
        f'{i} {j} {n} {m} {k} {alpha} {beta} {iterations}\n')


def read(folder):
    """Returns the matrices by name, then k, alpha, beta and iterations."""
    values = (folder / 'problem.txt').read_text().split()
    i, j, n, m, k = map(int, values[:5])
    shapes = dict(x=(i, j), y=(n, j), z=(i, m),
                  w=(i, k), h=(k, j), a=(n, k), b=(k, m))
    matrices = {name: np.fromfile(folder / f'{name}.bin', '<f8').reshape(shape)
                for name, shape in shapes.items()
                if (folder / f'{name}.bin').exists()}
    return matrices, k, float(values[5]), float(values[6]), int(values[7])
