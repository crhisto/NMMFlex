"""The answers the Go and Rust versions are tested against must stay equal
to what this library computes. If this fails after an intended change, run
reference_cases/generate.py and then the Go and Rust tests."""

import importlib.util
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[2] / 'reference_cases'


def test_reference_cases_are_current():
    spec = importlib.util.spec_from_file_location('generate',
                                                  FOLDER / 'generate.py')
    generate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generate)

    stored = (FOLDER / 'cases.txt').read_text().split()
    current = generate.build().split()
    assert len(stored) == len(current)
    for old, new in zip(stored, current):
        if old != new:
            np.testing.assert_allclose(float(old), float(new), rtol=1e-9)
