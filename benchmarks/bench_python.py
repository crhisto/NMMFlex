"""Usage: bench_python.py FOLDER REPEATS"""

import sys
import time
from pathlib import Path

import pandas as pd

import problems
from NMMFlex.factorization import factorization

folder, repeats = Path(sys.argv[1]), int(sys.argv[2])
m, k, alpha, beta, iterations = problems.read(folder)


def frame(name):
    return pd.DataFrame(m[name]) if name in m else None


x, y, z = frame('x'), frame('y'), frame('z')
for repeat in range(repeats + 1):  # the first run only warms up
    initial = {'initialized_' + name: m[name].copy()
               for name in 'whab' if name in m}
    start = time.perf_counter()
    result = factorization().run_deconvolution_multiple(
        x_matrix=x, y_matrix=y, z_matrix=z, k=k, alpha=alpha, beta=beta,
        delta_threshold=1e-300, max_iterations=iterations, verbose=False,
        **initial)
    if repeat:
        print('seconds', time.perf_counter() - start)
result.h.to_numpy().astype('<f8').tofile(folder / 'result_h.bin')
