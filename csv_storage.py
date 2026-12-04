def format_csv_field(value):
    if value is None:
        return ""

    text = str(value)

    if any(character in text for character in (",", '"', "\r", "\n")):
        return '"' + text.replace('"', '""') + '"'

    return text


def write_csv_file(file_path, headers, data):
    for row_index, row in enumerate(data, start=1):
        if len(row) != len(headers):
            raise ValueError(
                f"Row {row_index} has {len(row)} fields; "
                f"expected {len(headers)}."
            )

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as output_file:
        output_file.write(
            ",".join(format_csv_field(value) for value in headers)
            + "\r\n"
        )

        for row_index, row in enumerate(data, start=1):
            output_file.write(
                ",".join(format_csv_field(value) for value in row)
                + "\r\n"
            )

    return len(data)
