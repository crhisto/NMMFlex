"""Time the Python, R, Go and Rust versions on the same problems.

    python benchmarks/run.py [--python PATH] [--repeats N] [PROBLEM ...]

Needs numpy. A language whose tools are missing is skipped. `--python` is
the interpreter for both the Python and the R runs; it needs the NMMFlex
requirements and a Python version that the installed reticulate supports.
Prints a Markdown table with the median seconds per run.
"""

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import problems

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ONE_THREAD = {name: '1' for name in ('OPENBLAS_NUM_THREADS',
                                     'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                     'VECLIB_MAXIMUM_THREADS')}


def build(folder):
    """Compile what is available and return {version: (command, env)}."""
    env = dict(PYTHONPATH=str(ROOT / 'NMMFlexPy' / 'src'),
               RETICULATE_PYTHON=args.python)
    python = [args.python, '-W', 'ignore', str(HERE / 'bench_python.py')]
    versions = {'Python, 1 thread': (python, [], {**env, **ONE_THREAD}),
                'Python': (python, [], env)}
    if shutil.which('Rscript') and subprocess.run(
            ['Rscript', '-e', 'loadNamespace("DecoFlex")'],
            capture_output=True).returncode == 0:
        versions['R (DecoFlex)'] = (['Rscript', str(HERE / 'bench_r.R')],
                                    [], env)
    if shutil.which('go'):
        go = str(folder / 'bench_go')
        subprocess.run(['go', 'build', '-o', go, './cmd/bench'],
                       cwd=ROOT / 'NMMFlexGo', check=True)
        versions['Go, 1 thread'] = ([go], ['1'], {})
        versions['Go'] = ([go], ['0'], {})
    if shutil.which('cargo'):
        target = folder / 'rust'
        subprocess.run(['cargo', 'build', '--quiet', '--release',
                        '--example', 'bench', '--target-dir', str(target)],
                       cwd=ROOT / 'NMMFlexRust', check=True)
        rust = str(target / 'release' / 'examples' / 'bench')
        versions['Rust, 1 thread'] = ([rust], ['1'], {})
        versions['Rust'] = ([rust], ['0'], {})
    return versions


def run(version, folder):
    """Returns the median seconds and the H matrix that was found."""
    command, extra, env = version
    result = folder / 'result_h.bin'
    result.unlink(missing_ok=True)
    done = subprocess.run([*command, str(folder), str(args.repeats), *extra],
                          env={**os.environ, **env}, capture_output=True,
                          text=True)
    if done.returncode:
        sys.exit(f'{command} failed:\n{done.stderr[-2000:]}')
    seconds = [float(line.split()[1]) for line in done.stdout.splitlines()
               if line.startswith('seconds ')]
    assert len(seconds) == args.repeats
    return statistics.median(seconds), np.fromfile(result, '<f8')


def startup():
    """Seconds until NMMFlex can be called from Python and from R."""
    env = {**os.environ, 'RETICULATE_PYTHON': args.python,
           'PYTHONPATH': str(ROOT / 'NMMFlexPy' / 'src')}
    r_code = ('invisible(loadNamespace("DecoFlex"));'
              'invisible(reticulate::import("NMMFlex"))')
    for name, command in {
            'Python': [args.python, '-W', 'ignore', '-c', 'import NMMFlex'],
            'R (DecoFlex)': ['Rscript', '-e', r_code]}.items():
        if name in versions:
            times = []
            for _ in range(3):
                start = time.perf_counter()
                subprocess.run(command, env=env, capture_output=True,
                               check=True)
                times.append(time.perf_counter() - start)
            print(f'Starting {name}: {statistics.median(times):.1f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('problems', nargs='*', default=[])
    args = parser.parse_args()
    names = args.problems or list(problems.PROBLEMS)
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        versions = build(temporary)
        print('| Version |', ' | '.join(names), '|')
        print('|---|' + '---:|' * len(names))
        table = {version: [] for version in versions}
        for name in names:
            folder = temporary / name
            folder.mkdir()
            problems.write(name, folder)
            expected = None
            for version, how in versions.items():
                seconds, h = run(how, folder)
                expected = h if expected is None else expected
                np.testing.assert_allclose(h, expected, rtol=1e-6,
                                           err_msg=f'{version} on {name}')
                table[version].append(f'{seconds:.3f}')
            shutil.rmtree(folder)
        for version, cells in table.items():
            print('|', version, '|', ' | '.join(cells), '|')
        print(f'\nAll versions found the same H on: {", ".join(names)}.\n')
        startup()
