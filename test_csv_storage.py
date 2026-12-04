import csv
import os
import tempfile
import unittest

from csv_storage import format_csv_field, write_csv_file


class CsvStorageTests(unittest.TestCase):
    def test_writes_escaped_rows_that_round_trip_through_csv_reader(self):
        headers = ["Name", "Notes", "Value"]
        rows = [
            ["Cholesterol, fasting", 'said "high"', "1.25"],
            ["Exercise", "line one\nline two", "0"],
            ["Cafe", "plain", None]
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = os.path.join(
                temporary_directory,
                "processed.csv"
            )

            saved_count = write_csv_file(output_path, headers, rows)

            with open(
                output_path,
                "r",
                newline="",
                encoding="utf-8"
            ) as source:
                written_rows = list(csv.reader(source))

        self.assertEqual(saved_count, 3)
        self.assertEqual(written_rows, [headers] + [
            ["Cholesterol, fasting", 'said "high"', "1.25"],
            ["Exercise", "line one\nline two", "0"],
            ["Cafe", "plain", ""]
        ])

    def test_rejects_mismatched_rows_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = os.path.join(
                temporary_directory,
                "invalid.csv"
            )

            with self.assertRaisesRegex(ValueError, "expected 2"):
                write_csv_file(output_path, ["A", "B"], [["only one"]])

            self.assertFalse(os.path.exists(output_path))

    def test_formats_simple_and_quoted_fields(self):
        self.assertEqual(format_csv_field("plain"), "plain")
        self.assertEqual(format_csv_field('has "quote"'), '"has ""quote"""')
        self.assertEqual(format_csv_field(None), "")


if __name__ == "__main__":
    unittest.main()
