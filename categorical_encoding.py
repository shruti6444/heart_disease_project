from missing_values import is_missing


def encode_categorical_columns(headers, data, category_mappings=None):
    mappings = {}

    if category_mappings is not None:
        for column, mapping in category_mappings.items():
            mappings[column] = mapping.copy()

    categorical_indices = set()

    for column_index, column in enumerate(headers):
        if column in mappings:
            categorical_indices.add(column_index)
            continue

        for row in data:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                float(row[column_index])
            except ValueError:
                categorical_indices.add(column_index)
                break

    for column_index in categorical_indices:
        column = headers[column_index]
        if column not in mappings:
            mappings[column] = {}

    encoded_data = []

    for row in data:
        encoded_row = row.copy()

        for column_index in categorical_indices:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            column = headers[column_index]
            value = row[column_index]
            mapping = mappings[column]

            if value not in mapping:
                mapping[value] = max(mapping.values(), default=-1) + 1

            encoded_row[column_index] = str(mapping[value])

        encoded_data.append(encoded_row)

    return encoded_data, mappings
