import math
import unittest

from src.metrics import (
    classification_metrics,
    kl_divergence,
    ks_statistic,
    population_stability_index,
)


class TestDriftMetrics(unittest.TestCase):
    def test_psi_identical_distributions_is_zero(self):
        values = list(range(100))
        self.assertAlmostEqual(population_stability_index(values, values), 0.0, places=9)

    def test_psi_known_categorical_value(self):
        # ref 50/50, cur 25/75 -> PSI = (0.25-0.5)ln(0.5) + (0.75-0.5)ln(1.5)
        reference = ["a"] * 50 + ["b"] * 50
        current = ["a"] * 25 + ["b"] * 75
        expected = (0.25 - 0.5) * math.log(0.5) + (0.75 - 0.5) * math.log(1.5)
        self.assertAlmostEqual(population_stability_index(reference, current),
                               expected, places=6)

    def test_psi_shifted_numeric_is_large(self):
        reference = [float(i) for i in range(200)]
        current = [float(i) + 100 for i in range(200)]
        self.assertGreater(population_stability_index(reference, current), 0.25)

    def test_kl_identical_is_zero_and_known_value(self):
        reference = ["a"] * 50 + ["b"] * 50
        self.assertAlmostEqual(kl_divergence(reference, reference), 0.0, places=9)
        current = ["a"] * 25 + ["b"] * 75
        expected = 0.25 * math.log(0.25 / 0.5) + 0.75 * math.log(0.75 / 0.5)
        self.assertAlmostEqual(kl_divergence(reference, current), expected, places=6)

    def test_kl_is_asymmetric(self):
        a = ["x"] * 90 + ["y"] * 10
        b = ["x"] * 50 + ["y"] * 50
        self.assertNotAlmostEqual(kl_divergence(a, b), kl_divergence(b, a), places=3)

    def test_ks_identical_is_zero(self):
        self.assertEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)

    def test_ks_disjoint_is_one(self):
        self.assertEqual(ks_statistic([1, 2, 3], [10, 20, 30]), 1.0)

    def test_ks_known_value(self):
        # ECDFs differ by 0.5 at x=2 (ref 2/4, cur 0/4... cur=[3,4,5,6])
        self.assertAlmostEqual(ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]), 0.5)

    def test_ks_ignores_non_numeric(self):
        self.assertEqual(ks_statistic(["a", "b"], ["c"]), 0.0)


class TestClassificationMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m = classification_metrics([0, 1, 1, 0], [0, 1, 1, 0])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 1.0)

    def test_known_confusion_matrix(self):
        # TP=2, FP=1, FN=1, TN=2 -> acc 4/6, precision 2/3, recall 2/3
        m = classification_metrics([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0])
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)

    def test_missing_labels_skipped(self):
        m = classification_metrics([1, 0, 1], [1, None, ""])
        self.assertEqual(m["n"], 1)
        self.assertEqual(m["accuracy"], 1.0)

    def test_no_labels_returns_nulls(self):
        m = classification_metrics([1, 0], [None, None])
        self.assertEqual(m["n"], 0)
        self.assertIsNone(m["accuracy"])


if __name__ == "__main__":
    unittest.main()
