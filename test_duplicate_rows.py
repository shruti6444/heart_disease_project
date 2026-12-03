import unittest

from duplicate_rows import remove_duplicate_rows


class DuplicateRowTests(unittest.TestCase):
    def test_removes_non_adjacent_exact_duplicates_and_reports_first_match(self):
        data = [
            ["40", "M"],
            ["41", "F"],
            ["40", "M"],
            ["40", "M"]
        ]

        unique_data, duplicates = remove_duplicate_rows(data)

        self.assertEqual(unique_data, [["40", "M"], ["41", "F"]])
        self.assertEqual(
            duplicates,
            [
                {
                    "record_number": 3,
                    "matches_record_number": 1,
                    "values": ["40", "M"]
                },
                {
                    "record_number": 4,
                    "matches_record_number": 1,
                    "values": ["40", "M"]
                }
            ]
        )
        self.assertEqual(len(data), 4)

    def test_keeps_rows_that_differ_in_one_field(self):
        data = [["40", "M"], ["40", "F"]]

        unique_data, duplicates = remove_duplicate_rows(data)

        self.assertEqual(unique_data, data)
        self.assertEqual(duplicates, [])


if __name__ == "__main__":
    unittest.main()
