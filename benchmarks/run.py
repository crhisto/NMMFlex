"""Time the Python, R, Go and Rust versions on the same problems.

    python benchmarks/run.py [--python PATH] [--repeats N] [PROBLEM ...]

Prints Markdown tables with the median seconds per call and how many times
faster than Python that is. A run of every problem also saves the numbers
in results/speed.json, for plots.py. `--python` is the interpreter for both
the Python and the R runs.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import problems
import versions

RESULTS = versions.HERE / 'results'


def startup(python, names):
    """Median seconds until NMMFlex can be called from Python and from R."""
    r_code = ('invisible(loadNamespace("DecoFlex"));'
              'invisible(reticulate::import("NMMFlex"))')
    commands = {'Python': [python, '-W', 'ignore', '-c', 'import NMMFlex'],
                'R (DecoFlex)': ['Rscript', '-e', r_code]}
    out = {}
    for name in names & commands.keys():
        times = []
        for _ in range(3):
            start = time.perf_counter()
            subprocess.run(commands[name], capture_output=True, check=True,
                           env={**os.environ, **versions.python_env(python)})
            times.append(time.perf_counter() - start)
        out[name] = statistics.median(times)
    return out


def table(names, seconds, cell):
    lines = ['| Version | ' + ' | '.join(names) + ' |',
             '|---|' + '---:|' * len(names)]
    for version, row in seconds.items():
        lines.append(f'| {version} | '
                     + ' | '.join(cell(row, name) for name in names) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('problems', nargs='*')
    args = parser.parse_args()
    names = args.problems or problems.SPEED
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        available = versions.build(temporary, args.python, one_thread=True)
        folder = temporary / 'problem'
        folder.mkdir()
        seconds = {version: {} for version in available}
        for name in names:
            problem = (problems.simulated(name) if name in problems.SIMULATED
                       else problems.tumors_x_y())
            expected = None
            for version, how in available.items():
                seconds[version][name], found = versions.run(
                    how, folder, *problem, args.repeats)
                expected = expected or found
                for factor, values in found.items():
                    np.testing.assert_allclose(
                        values, expected[factor], rtol=1e-6, atol=1e-9,
                        err_msg=f'{factor} of {version} on {name}')
    python = seconds['Python']
    print(table(names, seconds, lambda row, name: f'{row[name]:.3f}'))
    print(table(names, seconds,
                lambda row, name: f'{python[name] / row[name]:.2f}x'))
    start = startup(args.python, available.keys())
    print('Seconds to start:', start)
    if not args.problems:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / 'speed.json').write_text(json.dumps(
            dict(seconds=seconds, startup=start), indent=1) + '\n')


if __name__ == '__main__':
    main()
