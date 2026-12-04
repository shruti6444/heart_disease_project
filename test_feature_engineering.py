import unittest

from feature_engineering import add_cholesterol_maxhr_risk_factor


class RiskFactorFeatureTests(unittest.TestCase):
    def test_builds_percentile_interaction_feature_from_legacy_headers(self):
        headers = ["chol", "thalach"]
        data = [
            ["100", "200"],
            ["200", "150"],
            ["300", "100"],
            ["400", "50"]
        ]

        engineered_headers, engineered_data, details = (
            add_cholesterol_maxhr_risk_factor(headers, data)
        )

        self.assertEqual(engineered_headers, ["chol", "thalach", "risk_factor"])
        self.assertEqual(engineered_data[0][-1], "10.31")
        self.assertEqual(engineered_data[-1][-1], "85.31")
        self.assertEqual(details[0]["Cholesterol Percentile"], 12.5)
        self.assertEqual(details[0]["Low MaxHR Percentile"], 12.5)
        self.assertEqual(details[0]["Interaction Term"], 1.56)
        self.assertEqual(data[0], ["100", "200"])

    def test_nonpositive_or_missing_measurements_are_not_ranked(self):
        headers = ["Cholesterol", "MaxHR"]
        data = [
            ["200", "120"],
            ["0", "140"],
            ["300", "0"],
            ["?", "150"]
        ]

        _, engineered_data, details = add_cholesterol_maxhr_risk_factor(
            headers,
            data
        )

        self.assertEqual(engineered_data[0][-1], "45.0")
        self.assertEqual(
            [row[-1] for row in engineered_data[1:]],
            ["?", "?", "?"]
        )
        self.assertIsNone(details[1]["risk_factor"])
        self.assertIsNone(details[2]["risk_factor"])

    def test_reports_missing_source_columns(self):
        with self.assertRaisesRegex(ValueError, "Cholesterol/chol and MaxHR/thalach"):
            add_cholesterol_maxhr_risk_factor(
                ["Age", "MaxHR"],
                [["50", "120"]]
            )


if __name__ == "__main__":
    unittest.main()
