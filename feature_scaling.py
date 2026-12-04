from missing_values import is_missing


def _manually_sorted(values):
    sorted_values = values.copy()
    value_count = len(sorted_values)

    for pass_index in range(value_count):
        for value_index in range(0, value_count - pass_index - 1):
            if sorted_values[value_index] > sorted_values[value_index + 1]:
                sorted_values[value_index], sorted_values[value_index + 1] = (
                    sorted_values[value_index + 1],
                    sorted_values[value_index]
                )

    return sorted_values


def _percentile_from_sorted(sorted_values, percentile):
    if not sorted_values:
        return 0

    position = (len(sorted_values) - 1) * percentile / 100
    lower_index = int(position)
    upper_index = lower_index + 1

    if upper_index >= len(sorted_values):
        return sorted_values[lower_index]

    fraction = position - lower_index
    return (
        sorted_values[lower_index]
        + (sorted_values[upper_index] - sorted_values[lower_index]) * fraction
    )


def calculate_manual_quartiles(values):
    if not values:
        return {
            "q1": 0,
            "median": 0,
            "q3": 0
        }

    sorted_values = _manually_sorted(values)

    return {
        "q1": _percentile_from_sorted(sorted_values, 25),
        "median": _percentile_from_sorted(sorted_values, 50),
        "q3": _percentile_from_sorted(sorted_values, 75)
    }


def robust_scale_features(
    headers,
    data,
    numeric_columns,
    categorical_columns=None,
    target_column="HeartDisease"
):
    categorical_columns = set(categorical_columns or [])
    feature_columns = []

    for column in numeric_columns:
        if column in categorical_columns or column == target_column:
            continue

        feature_columns.append(column)

    scaling_parameters = {}

    for column in feature_columns:
        column_index = headers.index(column)
        values = []

        for row in data:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                values.append(float(row[column_index]))
            except ValueError:
                continue

        if not values:
            continue

        quartiles = calculate_manual_quartiles(values)
        median = quartiles["median"]
        first_quartile = quartiles["q1"]
        third_quartile = quartiles["q3"]
        interquartile_range = third_quartile - first_quartile

        # A unit scale preserves offsets when the robust spread is zero.
        applied_scale = interquartile_range
        if applied_scale == 0:
            applied_scale = 1

        scaling_parameters[column] = {
            "median": median,
            "q1": first_quartile,
            "q3": third_quartile,
            "iqr": interquartile_range,
            "applied_scale": applied_scale
        }

    scaled_data = []

    for row in data:
        scaled_row = row.copy()

        for column, parameters in scaling_parameters.items():
            column_index = headers.index(column)

            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                value = float(row[column_index])
            except ValueError:
                continue

            scaled_value = (
                value - parameters["median"]
            ) / parameters["applied_scale"]
            scaled_row[column_index] = str(round(scaled_value, 6))

        scaled_data.append(scaled_row)

    return scaled_data, scaling_parameters
