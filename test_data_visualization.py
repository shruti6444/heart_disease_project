import unittest

from data_visualization import (
    create_distribution_figure,
    create_outcome_comparison_figure
)
import matplotlib.pyplot as plt


class DistributionFigureTests(unittest.TestCase):
    def test_builds_all_column_distributions_and_outcome_comparisons(self):
        headers = ["Age", "Sex", "HeartDisease"]
        data = [
            [str(age), str(age % 2), str((age + 1) % 2)]
            for age in range(40, 52)
        ]
        category_mappings = {"Sex": {"F": 0, "M": 1}}

        distribution = create_distribution_figure(
            headers,
            data,
            headers,
            category_mappings
        )
        comparison = create_outcome_comparison_figure(
            headers,
            data,
            headers,
            category_mappings
        )

        self.assertEqual(
            sum(axis.get_visible() for axis in distribution.axes),
            len(headers)
        )
        self.assertEqual(
            sum(axis.get_visible() for axis in comparison.axes),
            len(headers) - 1
        )
        self.assertTrue(distribution.axes[0].lines)
        self.assertTrue(comparison.axes[1].patches)

        plt.close(distribution)
        plt.close(comparison)


if __name__ == "__main__":
    unittest.main()
