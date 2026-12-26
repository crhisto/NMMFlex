import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.NMMFlex.factorization import factorization

DATA = Path(__file__).parent / 'data'


class test_NMMFlex_sparseness_deconvolution(unittest.TestCase):
    bulk_methylation_matrix = None
    expected_proportions = None
    bulk_expression_matrix = None
    data_expression_auxiliary_matrix_random = None

    # This function will be called for each tests.
    def setUp(self):
        # Let's import the data
        self._import_test_data()

    def tearDown(self):
        del self.bulk_methylation_matrix
        del self.expected_proportions
        del self.bulk_expression_matrix
        del self.data_expression_auxiliary_matrix_random

    def _import_test_data(self):
        # Let's import the data
        self.bulk_methylation_matrix = pd.read_csv(
            DATA / 'meth_bulk_samples.filtered.markers.CpGs.500.csv',
            index_col=0)
        self.expected_proportions = pd.read_csv(
            DATA / 'expected.proportions.edec.markers.GpGs.500.csv',
            index_col=0)
        self.bulk_expression_matrix = pd.read_csv(
            DATA / 'gene_exp_mixtures.csv', index_col=0)
        self.data_expression_auxiliary_matrix_random = pd.DataFrame(
            data=np.random.rand(len(self.bulk_methylation_matrix.index),
                                len(self.bulk_methylation_matrix.columns)),
            index=self.bulk_methylation_matrix.index.values,
            columns=self.bulk_methylation_matrix.columns.values)

    def _check_sparse_matches_normal(self, y_matrix=None, alpha=0.0,
                                     initialized_a=None, max_iterations=10):
        x_normal = self.bulk_methylation_matrix
        # A NaN and a zero send the model through the sparse path.
        edited_rows = [0, 30]
        x_sparse = x_normal.copy()
        x_sparse.iloc[0, 1] = np.nan
        x_sparse.iloc[30, 1] = 0.0

        k = 4
        rng = np.random.default_rng(0)
        w = rng.random((x_normal.shape[0], k))
        h = rng.random((k, x_normal.shape[1]))

        def run(x_matrix):
            # run_deconvolution_multiple returns its own instance, so each
            # run needs a new one to keep the results apart.
            return factorization().run_deconvolution_multiple(
                x_matrix=x_matrix, y_matrix=y_matrix, z_matrix=None, k=k,
                alpha=alpha, max_iterations=max_iterations,
                initialized_w=w.copy(), initialized_h=h.copy(),
                initialized_a=initialized_a, verbose=False)

        normal, sparse = run(x_normal), run(x_sparse)
        self.assertFalse(normal.is_model_sparse)
        self.assertTrue(sparse.is_model_sparse)

        # Two edited cells out of 150,000 change their own rows of W and
        # barely move the rest of the solution.
        w_change = np.abs(normal.w.to_numpy() - sparse.w.to_numpy())
        self.assertTrue((w_change[edited_rows].max(axis=1) > 1e-3).all())
        self.assertLess(np.delete(w_change, edited_rows, axis=0).max(), 1e-3)
        np.testing.assert_allclose(sparse.h, normal.h, rtol=0, atol=1e-2)

    def test_simple_NMF_only_X(self):
        self._check_sparse_matches_normal()

    def test_simple_NMF_X_Y(self):
        rng = np.random.default_rng(1)
        self._check_sparse_matches_normal(
            y_matrix=self.bulk_expression_matrix, alpha=0.0001,
            initialized_a=rng.random((len(self.bulk_expression_matrix), 4)),
            max_iterations=2)


if __name__ == '__main__':
    unittest.main()
