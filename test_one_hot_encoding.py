import unittest

from categorical_encoding import one_hot_encode_categorical_columns


class OneHotEncodingTests(unittest.TestCase):
    def test_creates_manual_indicators_and_preserves_numeric_columns(self):
        headers = ["Age", "Sex"]
        data = [["40", "M"], ["50", "F"], ["45", "?"]]

        encoded_headers, encoded_data, mappings = (
            one_hot_encode_categorical_columns(headers, data)
        )

        self.assertEqual(
            encoded_headers,
            ["Age", "Sex__M", "Sex__F"]
        )
        self.assertEqual(
            encoded_data,
            [
                ["40", "1", "0"],
                ["50", "0", "1"],
                ["45", "0", "0"]
            ]
        )
        self.assertEqual(mappings["Sex"], {
            "M": "Sex__M",
            "F": "Sex__F"
        })

    def test_adds_new_category_column_when_reusing_mapping(self):
        original_headers, _, original_mapping = (
            one_hot_encode_categorical_columns(
                ["Age", "Sex"],
                [["40", "M"], ["50", "F"]]
            )
        )

        future_headers, future_data, future_mapping = (
            one_hot_encode_categorical_columns(
                ["Age", "Sex"],
                [["60", "X"], ["61", "M"]],
                original_mapping
            )
        )

        self.assertEqual(
            future_headers,
            ["Age", "Sex__M", "Sex__F", "Sex__X"]
        )
        self.assertEqual(
            future_data,
            [
                ["60", "0", "0", "1"],
                ["61", "1", "0", "0"]
            ]
        )
        self.assertEqual(original_headers, ["Age", "Sex__M", "Sex__F"])
        self.assertEqual(original_mapping["Sex"], {
            "M": "Sex__M",
            "F": "Sex__F"
        })
        self.assertEqual(future_mapping["Sex"]["X"], "Sex__X")

    def test_avoids_generated_column_name_collisions(self):
        headers, data, mappings = one_hot_encode_categorical_columns(
            ["Sex", "Sex__M"],
            [["M", "1"]]
        )

        self.assertEqual(headers, ["Sex__M__2", "Sex__M"])
        self.assertEqual(data, [["1", "1"]])
        self.assertEqual(mappings["Sex"]["M"], "Sex__M__2")


if __name__ == "__main__":
    unittest.main()
