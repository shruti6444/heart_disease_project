import unittest

from feature_scaling import robust_scale_features


class RobustScalingTests(unittest.TestCase):
    def test_scales_with_manual_median_and_iqr(self):
        headers = ["Age", "Sex", "HeartDisease"]
        data = [
            ["1", "0", "0"],
            ["2", "1", "1"],
            ["3", "0", "0"],
            ["4", "1", "1"],
            ["5", "0", "0"],
            ["1000", "1", "1"]
        ]

        scaled_data, parameters = robust_scale_features(
            headers,
            data,
            headers,
            categorical_columns=["Sex"],
            target_column="HeartDisease"
        )

        self.assertEqual(set(parameters), {"Age"})
        self.assertEqual(parameters["Age"]["median"], 3.5)
        self.assertEqual(parameters["Age"]["q1"], 2.25)
        self.assertEqual(parameters["Age"]["q3"], 4.75)
        self.assertEqual(parameters["Age"]["iqr"], 2.5)
        self.assertEqual(scaled_data[0], ["-1.0", "0", "0"])
        self.assertEqual(scaled_data[-1][0], "398.6")
        self.assertEqual(data[0], ["1", "0", "0"])

    def test_zero_iqr_uses_unit_scale_and_keeps_outlier_distance(self):
        headers = ["Feature"]
        data = [["5"], ["5"], ["5"], ["5"], ["100"]]

        scaled_data, parameters = robust_scale_features(
            headers,
            data,
            headers
        )

        self.assertEqual(parameters["Feature"]["iqr"], 0)
        self.assertEqual(parameters["Feature"]["applied_scale"], 1)
        self.assertEqual(scaled_data, [["0.0"], ["0.0"], ["0.0"], ["0.0"], ["95.0"]])

    def test_missing_values_are_preserved(self):
        headers = ["Feature"]
        data = [["1"], ["?"], ["1000"]]

        scaled_data, _ = robust_scale_features(headers, data, headers)

        self.assertEqual(scaled_data[1][0], "?")


if __name__ == "__main__":
    unittest.main()
