def rows_are_equal(first_row, second_row):
    if len(first_row) != len(second_row):
        return False

    for column_index in range(len(first_row)):
        if first_row[column_index] != second_row[column_index]:
            return False

    return True


def remove_duplicate_rows(data):
    unique_data = []
    first_record_numbers = []
    duplicate_records = []

    for record_index, row in enumerate(data):
        matching_record_number = None

        for unique_index, unique_row in enumerate(unique_data):
            if rows_are_equal(row, unique_row):
                matching_record_number = first_record_numbers[unique_index]
                break

        if matching_record_number is None:
            unique_data.append(row.copy())
            first_record_numbers.append(record_index + 1)
        else:
            duplicate_records.append({
                "record_number": record_index + 1,
                "matches_record_number": matching_record_number,
                "values": row.copy()
            })

    return unique_data, duplicate_records
