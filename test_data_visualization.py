import unittest

from data_visualization import (
    calculate_manual_histogram,
    create_distribution_figure,
    create_missing_values_figure,
    create_outcome_comparison_figure
)
import matplotlib.pyplot as plt


class DistributionFigureTests(unittest.TestCase):
    def test_missing_value_grid_marks_missing_cells_and_uses_gradient(self):
        figure = create_missing_values_figure(
            ["Age", "Sex"],
            [["40", ""], ["?", "M"], ["50", ""]]
        )

        self.assertIsNotNone(figure)
        cells = figure.axes[0].patches
        self.assertEqual(len(cells), 6)
        self.assertNotEqual(
            cells[0].get_facecolor(),
            cells[2].get_facecolor()
        )
        self.assertNotEqual(
            cells[2].get_facecolor(),
            cells[5].get_facecolor()
        )
        plt.close(figure)

    def test_missing_value_grid_is_omitted_when_data_has_no_missing_values(self):
        self.assertIsNone(create_missing_values_figure(
            ["Age", "Sex"],
            [["40", "F"], ["50", "M"]]
        ))

    def test_manual_binning_assigns_boundary_and_maximum_values(self):
        bin_edges, frequencies = calculate_manual_histogram(
            [0, 1, 1.5, 2, 3],
            2
        )

        self.assertEqual(bin_edges, [0.0, 1.5, 3.0])
        self.assertEqual(frequencies, [2, 3])

    def test_manual_binning_handles_constant_values(self):
        bin_edges, frequencies = calculate_manual_histogram([5, 5, 5], 8)

        self.assertEqual(bin_edges, [4.5, 5.5])
        self.assertEqual(frequencies, [3])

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
