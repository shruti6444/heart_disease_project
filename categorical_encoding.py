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


def _unique_dummy_name(column, category, reserved_names):
    base_name = f"{column}__{category}"
    candidate = base_name
    suffix = 2

    while candidate in reserved_names:
        candidate = f"{base_name}__{suffix}"
        suffix += 1

    reserved_names.add(candidate)
    return candidate


def one_hot_encode_categorical_columns(headers, data, category_mappings=None):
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

    reserved_names = set(headers)

    for mapping in mappings.values():
        for dummy_name in mapping.values():
            reserved_names.add(dummy_name)

    for row in data:
        for column_index in categorical_indices:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            column = headers[column_index]
            category = row[column_index]

            if category not in mappings[column]:
                mappings[column][category] = _unique_dummy_name(
                    column,
                    category,
                    reserved_names
                )

    encoded_headers = []

    for column_index, column in enumerate(headers):
        if column_index in categorical_indices:
            for dummy_name in mappings[column].values():
                encoded_headers.append(dummy_name)
        else:
            encoded_headers.append(column)

    encoded_data = []

    for row in data:
        encoded_row = []

        for column_index, column in enumerate(headers):
            if column_index not in categorical_indices:
                if column_index < len(row):
                    encoded_row.append(row[column_index])
                else:
                    encoded_row.append("")
                continue

            category = row[column_index] if column_index < len(row) else None
            category_mapping = mappings[column]

            for known_category in category_mapping:
                if (
                    not is_missing(category)
                    and category == known_category
                ):
                    encoded_row.append("1")
                else:
                    encoded_row.append("0")

        encoded_data.append(encoded_row)

    return encoded_headers, encoded_data, mappings
