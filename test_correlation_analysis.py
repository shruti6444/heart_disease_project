import unittest

from correlation_analysis import (
    calculate_linear_trendline,
    calculate_pearson_correlation,
    find_correlated_pairs
)


class CorrelationAnalysisTests(unittest.TestCase):
    def test_manual_pearson_correlation_handles_positive_negative_and_constant(self):
        self.assertAlmostEqual(
            calculate_pearson_correlation([1, 2, 3], [2, 4, 6]),
            1
        )
        self.assertAlmostEqual(
            calculate_pearson_correlation([1, 2, 3], [6, 4, 2]),
            -1
        )
        self.assertIsNone(
            calculate_pearson_correlation([1, 1, 1], [1, 2, 3])
        )

    def test_trendline_is_calculated_manually(self):
        self.assertEqual(
            calculate_linear_trendline([1, 2, 3], [2, 4, 6]),
            (2, 0)
        )

    def test_pair_selection_uses_pairwise_rows_and_threshold(self):
        headers = ["x", "y", "z"]
        data = [
            ["1", "2", "3"],
            ["2", "4", "2"],
            ["?", "?", "1"],
            ["4", "8", "0"]
        ]

        pairs = find_correlated_pairs(headers, data, headers, 0.99)

        xy_pair = next(
            pair for pair in pairs
            if pair["feature_x"] == "x" and pair["feature_y"] == "y"
        )
        self.assertAlmostEqual(xy_pair["correlation"], 1)
        self.assertEqual(xy_pair["observations"], 3)

    def test_nonpositive_cholesterol_is_skipped(self):
        headers = ["Cholesterol", "Age"]
        data = [
            ["0", "100"],
            ["100", "1"],
            ["200", "2"],
            ["300", "3"]
        ]

        pairs = find_correlated_pairs(headers, data, headers, 0.99)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["observations"], 3)
        self.assertAlmostEqual(pairs[0]["correlation"], 1)


if __name__ == "__main__":
    unittest.main()
