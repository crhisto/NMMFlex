"""Usage: bench_python.py FOLDER REPEATS"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import problems
from NMMFlex.factorization import factorization

folder, repeats = Path(sys.argv[1]), int(sys.argv[2])
m, k, settings = problems.read(folder)


def frame(name):
    return pd.DataFrame(m[name]) if name in m else None


x, y, z, fixed_w = frame('x'), frame('y'), frame('z'), frame('fixed_w')
for name in 'wh':
    if 'partial_' + name in m:
        known = m['partial_' + name]
        settings[f'partial_{name}_fixed'] = pd.DataFrame(np.nan_to_num(known))
        settings[f'{name}_mask_fixed'] = pd.DataFrame(~np.isnan(known))
for repeat in range(repeats + 1):  # the first run only warms up
    initial = {'initialized_' + name: m[name].copy()
               for name in 'whab' if name in m}
    start = time.perf_counter()
    result = factorization().run_deconvolution_multiple(
        x_matrix=x, y_matrix=y, z_matrix=z, k=k, fixed_w=fixed_w,
        delta_threshold=1e-300, verbose=False, **settings, **initial)
    if repeat:
        print('seconds', time.perf_counter() - start)
for name in 'whab':
    if name in m:
        getattr(result, name).to_numpy().astype('<f8').tofile(
            folder / f'result_{name}.bin')
