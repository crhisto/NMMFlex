"""Check every version against answers that are known beforehand.

    python benchmarks/accuracy.py [--python PATH]

1. full: X, Y and Z made from known W, H, A and B. All four have to be
   found from the three matrices, starting from random values.

W is given in the others, so there is one best H:

2. exact: X = W·H without noise. Solved with more and more iterations to
   see how fast each version gets to H.
3. mixtures: cell types with real methylation profiles, mixed in known
   proportions, with more and more noise.
4. optimum: real tumors without the proportion constraint. The lowest
   divergence is also found by scipy's L-BFGS-B, a general algorithm that
   shares nothing with the updates of NMMFlex.
5. tumors: the same tumors with the constraint, against the estimates of
   EDec. This compares two methods. Nobody knows the true proportions.

Stops if a version differs from Python by more than 1e-6. Saves the numbers
in results/accuracy.json, for plots.py.
"""

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import problems
import versions

STEPS = [1, 3, 10, 30, 100, 300]
FULL_NOISE = [0.0, 0.1]
NOISE = [0.0, 0.05, 0.1, 0.2, 0.4]


def divergence(x, estimate):
    return float(np.sum(x * np.log(x / estimate) - x + estimate))


def general_optimum(x, w):
    """The lowest divergence, found for each sample on its own."""
    def loss(h, sample):
        estimate = w @ h
        value = np.sum(estimate - sample * np.log(estimate))
        return value, w.T @ (1 - sample / estimate)

    columns = [minimize(loss, np.full(w.shape[1], 0.25), args=(sample,),
                        jac=True, method='L-BFGS-B',
                        bounds=[(1e-12, None)] * w.shape[1],
                        options=dict(ftol=1e-15, gtol=1e-10, maxiter=5000)).x
               for sample in x.T]
    return np.array(columns).T


def errors(h, truth):
    return dict(mean_error=float(np.abs(h - truth).mean()),
                largest_error=float(np.abs(h - truth).max()))


def same_order(found, truth):
    """The components come out in any order. Puts them in the order of the
    true ones, the way that fits H best."""
    order = list(min(
        itertools.permutations(range(len(truth['h']))),
        key=lambda rows: np.abs(found['h'][list(rows)] - truth['h']).sum()))
    return {name: factor[order] if name in 'hb' else factor[:, order]
            for name, factor in found.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()
    out = dict(full={}, exact={}, mixtures={}, optimum={}, tumors={})
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        available = versions.build(temporary, args.python)
        folder = temporary / 'problem'
        folder.mkdir()

        def solve(*problem, repeats=1):
            first = None
            for version, how in available.items():
                seconds, found = versions.run(how, folder, *problem,
                                              repeats)
                first = first or found
                apart = max(float(np.abs(found[name] - first[name]).max())
                            for name in found)
                assert apart < 1e-6, f'{version} differs by {apart}'
                yield version, seconds, found, dict(from_python=apart)

        for noise in FULL_NOISE:
            *problem, truth = problems.full_model(noise)
            for version, seconds, found, apart in solve(*problem):
                found = same_order(found, truth)
                out['full'].setdefault(version, []).append(dict(
                    noise=noise, seconds=seconds, **apart,
                    **{name: errors(found[name], truth[name])
                       for name in truth}))
                if version == 'Python':
                    out['shown'] = dict(
                        noise=noise,
                        known={n: truth[n].round(5).tolist() for n in truth},
                        found={n: found[n].round(5).tolist() for n in truth})

        for iterations in STEPS:
            *problem, truth = problems.exact(iterations)
            for version, seconds, found, apart in solve(*problem, repeats=3):
                out['exact'].setdefault(version, []).append(dict(
                    iterations=iterations, seconds=seconds,
                    **errors(found['h'], truth), **apart))

        for noise in NOISE:
            *problem, truth = problems.cell_mixtures(noise)
            for version, seconds, found, apart in solve(*problem):
                out['mixtures'].setdefault(version, []).append(dict(
                    noise=noise, seconds=seconds,
                    **errors(found['h'], truth), **apart))

        matrices, settings, _ = problems.tumors_held_out(5000, proportions=0)
        x, w = matrices['x'], matrices['fixed_w']
        best = general_optimum(x, w)
        out['optimum']['scipy L-BFGS-B'] = dict(
            divergence=divergence(x, w @ best))
        for version, _, found, apart in solve(matrices, settings):
            out['optimum'][version] = dict(
                divergence=divergence(x, w @ found['h']),
                from_scipy=float(np.abs(found['h'] - best).max()), **apart)

        *problem, edec = problems.tumors_held_out(1000)
        for version, _, found, apart in solve(*problem):
            out['tumors'][version] = dict(**errors(found['h'], edec), **apart)

    versions.HERE.joinpath('results').mkdir(exist_ok=True)
    (versions.HERE / 'results' / 'accuracy.json').write_text(
        json.dumps(out) + '\n')
    out.pop('shown')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
