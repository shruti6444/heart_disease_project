import unittest

from missing_values import mode_imputation


class ModeImputationTests(unittest.TestCase):
    def test_imputes_categorical_values_without_mutating_input(self):
        data = [
            ["F", "10"],
            ["M", "20"],
            ["F", "?"],
            ["?", "30"]
        ]

        result = mode_imputation(data, ["Sex", "Age"])

        self.assertEqual(
            result,
            [
                ["F", "10"],
                ["M", "20"],
                ["F", "10"],
                ["F", "30"]
            ]
        )
        self.assertEqual(data[2], ["F", "?"])

    def test_leaves_fully_missing_column_unchanged(self):
        data = [["?", "F"], ["", "M"]]

        result = mode_imputation(data, ["ChestPainType", "Sex"])

        self.assertEqual(result, [["?", "F"], ["", "M"]])


if __name__ == "__main__":
    unittest.main()
