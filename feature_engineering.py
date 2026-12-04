import math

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


def _midrank_percentiles(values):
    sorted_values = _manually_sorted(values)
    percentile_by_value = {}
    value_count = len(sorted_values)
    start_index = 0

    while start_index < value_count:
        end_index = start_index + 1

        while (
            end_index < value_count
            and sorted_values[end_index] == sorted_values[start_index]
        ):
            end_index += 1

        tie_count = end_index - start_index
        percentile = (
            (start_index + tie_count / 2)
            / value_count
            * 100
        )
        percentile_by_value[sorted_values[start_index]] = percentile
        start_index = end_index

    return percentile_by_value


def _find_column_index(headers, accepted_names):
    for column_index, column in enumerate(headers):
        if str(column).strip().lower() in accepted_names:
            return column_index

    return None


def add_cholesterol_maxhr_risk_factor(
    headers,
    data,
    feature_name="risk_factor"
):
    cholesterol_index = _find_column_index(
        headers,
        {"cholesterol", "chol"}
    )
    maxhr_index = _find_column_index(
        headers,
        {"maxhr", "thalach"}
    )

    if cholesterol_index is None or maxhr_index is None:
        raise ValueError(
            "The dataset must contain Cholesterol/chol and MaxHR/thalach columns."
        )

    if any(str(column).strip().lower() == feature_name.lower() for column in headers):
        raise ValueError(
            f"A column named {feature_name} already exists."
        )

    valid_records = []
    cholesterol_values = []
    maxhr_values = []

    for record_index, row in enumerate(data):
        if (
            cholesterol_index >= len(row)
            or maxhr_index >= len(row)
            or is_missing(row[cholesterol_index])
            or is_missing(row[maxhr_index])
        ):
            continue

        try:
            cholesterol = float(row[cholesterol_index])
            maxhr = float(row[maxhr_index])
        except ValueError:
            continue

        if (
            not math.isfinite(cholesterol)
            or not math.isfinite(maxhr)
            or cholesterol <= 0
            or maxhr <= 0
        ):
            continue

        valid_records.append((record_index, cholesterol, maxhr))
        cholesterol_values.append(cholesterol)
        maxhr_values.append(maxhr)

    cholesterol_percentiles = _midrank_percentiles(cholesterol_values)
    maxhr_percentiles = _midrank_percentiles(maxhr_values)
    detail_by_record = {}

    for record_index, cholesterol, maxhr in valid_records:
        cholesterol_percentile = cholesterol_percentiles[cholesterol]
        maxhr_percentile = maxhr_percentiles[maxhr]
        low_maxhr_percentile = 100 - maxhr_percentile
        interaction_term = (
            cholesterol_percentile * low_maxhr_percentile / 100
        )
        risk_factor = (
            0.40 * cholesterol_percentile
            + 0.40 * low_maxhr_percentile
            + 0.20 * interaction_term
        )

        detail_by_record[record_index] = {
            "Record": record_index + 1,
            "Cholesterol": cholesterol,
            "Cholesterol Percentile": round(cholesterol_percentile, 2),
            "MaxHR": maxhr,
            "MaxHR Percentile": round(maxhr_percentile, 2),
            "Low MaxHR Percentile": round(low_maxhr_percentile, 2),
            "Interaction Term": round(interaction_term, 2),
            feature_name: round(risk_factor, 2)
        }

    engineered_headers = headers.copy()
    engineered_headers.append(feature_name)
    engineered_data = []
    feature_details = []

    for record_index, row in enumerate(data):
        engineered_row = row.copy()
        details = detail_by_record.get(record_index)

        if details is None:
            engineered_row.append("?")
            feature_details.append({
                "Record": record_index + 1,
                "Cholesterol": (
                    row[cholesterol_index]
                    if cholesterol_index < len(row)
                    else "?"
                ),
                "Cholesterol Percentile": None,
                "MaxHR": (
                    row[maxhr_index]
                    if maxhr_index < len(row)
                    else "?"
                ),
                "MaxHR Percentile": None,
                "Low MaxHR Percentile": None,
                "Interaction Term": None,
                feature_name: None
            })
        else:
            engineered_row.append(str(details[feature_name]))
            feature_details.append(details)

        engineered_data.append(engineered_row)

    return engineered_headers, engineered_data, feature_details
