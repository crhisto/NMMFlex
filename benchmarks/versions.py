"""Build and run every version of NMMFlex that this computer can run."""

import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

import problems

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ONE_THREAD = {name: '1' for name in ('OPENBLAS_NUM_THREADS',
                                     'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                     'VECLIB_MAXIMUM_THREADS')}


def python_env(python):
    return dict(PYTHONPATH=str(ROOT / 'NMMFlexPy' / 'src'),
                RETICULATE_PYTHON=python)


def build(folder, python, one_thread=False):
    """Returns {version: (command, last arguments, environment)}. Skips a
    language whose tools are missing."""
    env = python_env(python)
    script = [python, '-W', 'ignore', str(HERE / 'bench_python.py')]
    versions = {}
    if one_thread:
        versions['Python, 1 thread'] = script, [], {**env, **ONE_THREAD}
    versions['Python'] = script, [], env
    if shutil.which('Rscript') and subprocess.run(
            ['Rscript', '-e', 'loadNamespace("DecoFlex")'],
            capture_output=True).returncode == 0:
        versions['R (DecoFlex)'] = \
            ['Rscript', str(HERE / 'bench_r.R')], [], env
    programs = {}
    if shutil.which('go'):
        programs['Go'] = str(folder / 'bench_go')
        subprocess.run(['go', 'build', '-o', programs['Go'], './cmd/bench'],
                       cwd=ROOT / 'NMMFlexGo', check=True)
    if shutil.which('cargo'):
        target = folder / 'rust'
        programs['Rust'] = str(target / 'release' / 'examples' / 'bench')
        subprocess.run(['cargo', 'build', '--quiet', '--release',
                        '--example', 'bench', '--target-dir', str(target)],
                       cwd=ROOT / 'NMMFlexRust', check=True)
    for language, program in programs.items():
        if one_thread:
            versions[language + ', 1 thread'] = [program], ['1'], {}
        versions[language] = [program], ['0'], {}
    return versions


def run(version, folder, matrices, settings, repeats, one_thread=False):
    """Returns the median seconds of one call and the W, H, A, B it found.
    With 0 repeats nothing is timed."""
    command, last, env = version
    if one_thread:
        env = {**env, **ONE_THREAD}
        last = ['1' for _ in last]
    problems.write(folder, matrices, **settings)
    done = subprocess.run([*command, str(folder), str(repeats), *last],
                          env={**os.environ, **env}, capture_output=True,
                          text=True)
    if done.returncode:
        sys.exit(f'{command} failed:\n{done.stderr[-2000:]}')
    seconds = [float(line.split()[1]) for line in done.stdout.splitlines()
               if line.startswith('seconds ')]
    assert len(seconds) == repeats
    found = {name: np.fromfile(folder / f'result_{name}.bin',
                               '<f8').reshape(matrices[name].shape)
             for name in 'whab' if name in matrices}
    return statistics.median(seconds) if seconds else None, found
