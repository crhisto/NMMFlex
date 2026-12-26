"""Check every version against answers that are known beforehand.

    python benchmarks/accuracy.py [--python PATH] [CHECK ...]

1. full: X, Y and Z made from known W, H, A and B. All four have to be
   found from the three matrices, starting from random values.

2. partial: X, Y and Z again, from simulated and from real mixtures, when
   part of W or H is already known. Of 12 random starts, the one with the
   lowest divergence counts.

3. lab: tissues mixed in a lab in known proportions, with W taken from the
   pure samples, and again with W unknown.

W is given in the others, so there is one best H:

4. exact: X = W·H without noise. Solved with more and more iterations to
   see how fast each version gets to H.
5. mixtures: cell types with real methylation profiles, mixed in known
   proportions, with more and more noise.
6. optimum: real tumors without the proportion constraint. The lowest
   divergence is also found by scipy's L-BFGS-B, a general algorithm that
   shares nothing with the updates of NMMFlex.
7. tumors: the same tumors with the constraint, against the estimates of
   EDec. This compares two methods. Nobody knows the true proportions.

Stops if a version differs from Python by more than 1e-6 of the largest value
of a factor. Saves the numbers in results/accuracy.json, for plots.py. With
CHECK names, only those are run and the others keep their saved numbers.
"""

import argparse
import itertools
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import problems
import versions

STEPS = [1, 3, 10, 30, 100, 300]
STARTS = 12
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


def same_order(found, truth, known=None):
    """The components come out in any order. Puts them in the order of the
    true ones, the way that fits H best. Those with known values stay."""
    count = len(truth['h'])
    fixed = np.zeros(count, dtype=bool)
    for name, values in (known or {}).items():
        fixed |= ~np.isnan(values).all(axis=1 if name == 'partial_h' else 0)
    order = list(min(
        (rows for rows in itertools.permutations(range(count))
         if all(rows[k] == k for k in np.flatnonzero(fixed))),
        key=lambda rows: np.abs(found['h'][list(rows)] - truth['h']).sum()))
    return {name: factor[order] if name in 'hb' else factor[:, order]
            for name, factor in found.items()}


def full(solve):
    out = {}
    for noise in FULL_NOISE:
        *problem, truth = problems.full_model(noise)
        for version, seconds, found, apart in solve(*problem):
            found = same_order(found, truth)
            out.setdefault(version, []).append(dict(
                noise=noise, seconds=seconds, **apart,
                **{name: errors(found[name], truth[name]) for name in truth}))
            if version == 'Python':
                shown = dict(
                    noise=noise,
                    known={n: truth[n].round(5).tolist() for n in truth},
                    found={n: found[n].round(5).tolist() for n in truth})
    return {**out, 'shown': shown}


def exact(solve):
    out = {}
    for iterations in STEPS:
        *problem, truth = problems.exact(iterations)
        for version, seconds, found, apart in solve(*problem, repeats=3):
            out.setdefault(version, []).append(dict(
                iterations=iterations, seconds=seconds,
                **errors(found['h'], truth), **apart))
    return out


def mixtures(solve):
    out = {}
    for noise in NOISE:
        *problem, truth = problems.cell_mixtures(noise)
        for version, seconds, found, apart in solve(*problem):
            out.setdefault(version, []).append(dict(
                noise=noise, seconds=seconds,
                **errors(found['h'], truth), **apart))
    return out


def partial(solve):
    out = {}
    for name, (data, truth), iterations in (
            ('simulated', problems.cells_x_y_z(), 500),
            ('lab', problems.lab_x_y_z(), 200)):
        cases = [(case, None) for case in problems.KNOWN]
        cases += [(case, 'partial') for case in problems.KNOWN
                  if case.startswith('w') and case != 'w_all']

        def problem(case, scale_w, seed):
            return problems.partial(data, truth, case, scale_w, iterations,
                                    seed)

        def total(found):
            return sum(divergence(data[term], found[left] @ found[right])
                       for term, left, right in ('xwh', 'yah', 'zwb'))

        starts = [(*case, seed) for case in cases for seed in range(STARTS)]
        fastest = list(solve.available)[-1]
        tried = solve.together((fastest, problem(*start)) for start in starts)
        best = {}
        for (*case, seed), found in zip(starts, tried):
            best[tuple(case)] = min(best.get(tuple(case), (np.inf, 0)),
                                    (total(found), seed))
        jobs = [(case, version) for case in cases
                for version in solve.available]
        answers = solve.together((version, problem(*case, best[case][1]))
                                 for case, version in jobs)
        for (case, version), found in zip(jobs, answers):
            if version == 'Python':
                first = found
            apart = largest_difference(found, first, version)
            known = problems.known(truth, case[0])
            found = same_order(found, truth, known)
            unknown = np.isnan(known.get('partial_h', truth['h'] * np.nan))
            scaling = 'default_scaling' if case[1] else 'no_scaling'
            out.setdefault(name, {}).setdefault(case[0], {}).setdefault(
                scaling, {})[version] = dict(
                    divergence=total(found), **apart,
                    h=errors(found['h'][unknown], truth['h'][unknown]),
                    b=errors(found['b'], truth['b']))
    return out


def lab(solve):
    if not problems.LAB.exists():
        sys.exit(f'{problems.LAB} is missing. BENCHMARKS.md says where to '
                 f'get it.')
    out = {}
    for name, w_given in (('w_given', True), ('w_unknown', False)):
        *problem, truth = problems.lab_mixtures(w_given)
        for version, seconds, found, apart in solve(*problem):
            h = same_order({'h': found['h']}, {'h': truth})['h']
            out.setdefault(version, {})[name] = dict(
                seconds=seconds, **errors(h, truth), **apart,
                correlation=[float(np.corrcoef(a, b)[0, 1])
                             for a, b in zip(h, truth)])
            if w_given and version == 'Python':
                shown = dict(tissues=['Liver', 'Brain', 'Lung'],
                             known=truth.tolist(), found=h.round(5).tolist())
    return {**out, 'shown': shown}


def optimum(solve):
    matrices, settings, _ = problems.tumors_held_out(5000, proportions=0)
    x, w = matrices['x'], matrices['fixed_w']
    best = general_optimum(x, w)
    out = {'scipy L-BFGS-B': dict(divergence=divergence(x, w @ best))}
    for version, _, found, apart in solve(matrices, settings):
        out[version] = dict(
            divergence=divergence(x, w @ found['h']),
            from_scipy=float(np.abs(found['h'] - best).max()), **apart)
    return out


def tumors(solve):
    *problem, edec = problems.tumors_held_out(1000)
    return {version: dict(**errors(found['h'], edec), **apart)
            for version, _, found, apart in solve(*problem)}


CHECKS = dict(full=full, partial=partial, exact=exact, mixtures=mixtures, lab=lab,
              optimum=optimum, tumors=tumors)


def largest_difference(found, first, version):
    """The largest difference from Python, as a part of the largest value of
    the factor."""
    apart = max(float(np.abs(found[name] / first[name].max()
                             - first[name] / first[name].max()).max())
                for name in found)
    assert apart < 1e-6, f'{version} differs by {apart}'
    return dict(from_python=apart)


class Solver:
    """Solves a problem with every version."""

    def __init__(self, available, folder):
        self.available, self.folder = available, folder

    def __call__(self, *problem, repeats=1):
        first = None
        for version, how in self.available.items():
            seconds, found = versions.run(how, self.folder, *problem, repeats)
            first = first or found
            yield version, seconds, found, \
                largest_difference(found, first, version)

    def together(self, jobs):
        """Solves many (version, problem) pairs at the same time, on one
        thread each and without timing them."""
        def one(job):
            version, problem = job
            with tempfile.TemporaryDirectory() as folder:
                return versions.run(self.available[version], Path(folder),
                                    *problem, 0, one_thread=True)[1]

        with ThreadPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
            return list(pool.map(one, jobs))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('checks', nargs='*', metavar='CHECK')
    args = parser.parse_args()
    if unknown := set(args.checks) - CHECKS.keys():
        parser.error(f'unknown: {", ".join(unknown)}')
    results = versions.HERE / 'results' / 'accuracy.json'
    results.parent.mkdir(exist_ok=True)
    out = json.loads(results.read_text()) if results.exists() else {}
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        available = versions.build(temporary, args.python)
        folder = temporary / 'problem'
        folder.mkdir()
        solve = Solver(available, folder)
        for check in args.checks or CHECKS:
            out[check] = CHECKS[check](solve)
            results.write_text(json.dumps(out) + '\n')
            print(check, json.dumps({k: v for k, v in out[check].items()
                                     if k != 'shown'}, indent=1))


if __name__ == '__main__':
    main()
