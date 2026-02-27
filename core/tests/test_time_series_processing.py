import unittest
from .. import time_series_processing
import numpy as np


class TestTimeSeriesProcessing(unittest.TestCase):
    def test_shapes(self):
        source_args = ["b26_LSL_FIXED", "b27_LSL_FIXED"]
        target_args = ["b28_LSL_FIXED"]
        (
            spectra_source,
            y_source,
            spectra_target,
            y_target,
            domains_labels,
            egg_numbers_source,
            egg_numbers_target,
            matched_ts,
            wl_axis,
        ) = time_series_processing.process(
            source_args, target_args, True, reprocess=False
        )

        # Test data shapes and types
        self.assertIsInstance(spectra_source, np.ndarray)
        self.assertIsInstance(spectra_target, np.ndarray)
        self.assertIsInstance(y_source, np.ndarray)
        self.assertIsInstance(y_target, np.ndarray)
        self.assertEqual(spectra_source.shape[0], len(y_source))
        self.assertEqual(spectra_target.shape[0], len(y_target))
        self.assertEqual(domains_labels.shape[0], len(y_source) + len(y_target))
        self.assertEqual(egg_numbers_source.shape[0], len(y_source))
        self.assertEqual(egg_numbers_target.shape[0], len(y_target))

        # Test data types inside arrays
        self.assertEqual(spectra_source.dtype, np.float64)
        self.assertEqual(spectra_target.dtype, np.float64)
        self.assertEqual(y_source.dtype, np.bool_)
        self.assertEqual(y_target.dtype, np.bool_)
        self.assertEqual(domains_labels.dtype, np.float64)
        self.assertEqual(
            egg_numbers_source.dtype.kind, "U"
        )  # Egg number has 17 characters. To be safe, use 20
        self.assertEqual(egg_numbers_target.dtype.kind, "U")


if __name__ == "__main__":
    unittest.main()
