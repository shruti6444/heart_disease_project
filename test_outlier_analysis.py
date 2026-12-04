import unittest

from outlier_analysis import (
    analyze_feature_outliers,
    create_manual_boxplot_figure
)
import matplotlib.pyplot as plt


class ManualOutlierAnalysisTests(unittest.TestCase):
    def test_computes_quartiles_fences_and_outlier_records(self):
        headers = ["Age", "FastingBS", "Sex__M", "HeartDisease"]
        data = [
            ["1", "0", "1", "0"],
            ["2", "1", "0", "1"],
            ["3", "0", "1", "0"],
            ["4", "1", "0", "1"],
            ["5", "0", "1", "0"],
            ["100", "1", "0", "1"]
        ]

        results = analyze_feature_outliers(
            headers,
            data,
            headers,
            categorical_columns=["Sex__M"],
            target_column="HeartDisease"
        )

        self.assertEqual(len(results), 1)
        age_result = results[0]
        self.assertEqual(age_result["feature"], "Age")
        self.assertEqual(age_result["q1"], 2.25)
        self.assertEqual(age_result["median"], 3.5)
        self.assertEqual(age_result["q3"], 4.75)
        self.assertEqual(age_result["iqr"], 2.5)
        self.assertEqual(age_result["lower_fence"], -1.5)
        self.assertEqual(age_result["upper_fence"], 8.5)
        self.assertEqual(
            age_result["outliers"],
            [{
                "Record": 6,
                "Feature": "Age",
                "Value": 100.0,
                "Lower Fence": -1.5,
                "Upper Fence": 8.5
            }]
        )

    def test_boxplot_uses_manual_artists_and_marks_outlier(self):
        results = [{
            "feature": "Age",
            "values": [1, 2, 3, 4, 5, 100],
            "q1": 2.25,
            "median": 3.5,
            "q3": 4.75,
            "iqr": 2.5,
            "lower_fence": -1.5,
            "upper_fence": 8.5,
            "lower_whisker": 1,
            "upper_whisker": 5,
            "outliers": [{"Value": 100}]
        }]

        figure = create_manual_boxplot_figure(results)

        visible_axes = [
            axis for axis in figure.axes
            if axis.get_visible()
        ]
        self.assertEqual(len(visible_axes), 1)
        self.assertEqual(len(visible_axes[0].patches), 1)
        self.assertEqual(len(visible_axes[0].collections), 1)
        plt.close(figure)

    def test_nonpositive_cholesterol_is_excluded(self):
        headers = ["Cholesterol", "Age"]
        data = [
            ["0", "1"],
            ["100", "2"],
            ["200", "3"],
            ["300", "4"],
            ["400", "5"]
        ]

        results = analyze_feature_outliers(
            headers,
            data,
            headers
        )
        cholesterol_result = next(
            result for result in results
            if result["feature"] == "Cholesterol"
        )

        self.assertEqual(len(cholesterol_result["values"]), 4)
        self.assertNotIn(0, cholesterol_result["values"])

    def test_missing_and_nonfinite_values_are_ignored(self):
        headers = ["Age"]
        data = [
            ["1"],
            ["2"],
            ["3"],
            ["4"],
            ["5"],
            ["100"],
            ["na"],
            ["nan"],
            ["inf"],
            ["-inf"]
        ]

        results = analyze_feature_outliers(headers, data, headers)

        self.assertEqual(results[0]["values"], [
            1.0, 2.0, 3.0, 4.0, 5.0, 100.0
        ])
        self.assertEqual(
            [outlier["Record"] for outlier in results[0]["outliers"]],
            [6]
        )


if __name__ == "__main__":
    unittest.main()
