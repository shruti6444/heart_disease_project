# ============================================
# Missing Value Detection and Imputation
# ============================================


# --------------------------------------------
# Check whether a value is missing
# --------------------------------------------

def is_missing(value):

    if value is None:
        return True

    value = str(value).strip().lower()

    if value == "":
        return True

    if value == "na":
        return True

    if value == "n/a":
        return True

    if value == "null":
        return True

    if value == "none":
        return True

    if value == "?":
        return True

    if value == "-":
        return True

    return False


# --------------------------------------------
# Count missing values in each column
# --------------------------------------------

def find_missing_values(headers, data):

    missing_counts = {}

    for column_index in range(len(headers)):

        count = 0

        for row in data:

            if column_index >= len(row):
                count += 1

            elif is_missing(row[column_index]):
                count += 1

        missing_counts[
            headers[column_index]
        ] = count

    return missing_counts


# --------------------------------------------
# Get numerical values from a column
# --------------------------------------------

def get_numeric_values(data, column_index):

    values = []

    for row in data:

        if column_index >= len(row):
            continue

        value = row[column_index]

        if is_missing(value):
            continue

        try:
            values.append(float(value))

        except ValueError:
            continue

    return values


# --------------------------------------------
# Calculate mean manually
# --------------------------------------------

def manual_mean(values):

    if len(values) == 0:
        return 0

    total = 0

    for value in values:
        total += value

    return total / len(values)


# --------------------------------------------
# Calculate median manually
# --------------------------------------------

def manual_median(values):

    if len(values) == 0:
        return 0

    sorted_values = values.copy()

    n = len(sorted_values)

    # Bubble sort
    for i in range(n):

        for j in range(0, n - i - 1):

            if sorted_values[j] > sorted_values[j + 1]:

                temp = sorted_values[j]

                sorted_values[j] = (
                    sorted_values[j + 1]
                )

                sorted_values[j + 1] = temp

    if n % 2 == 1:

        return sorted_values[n // 2]

    else:

        middle1 = (n // 2) - 1

        middle2 = n // 2

        return (
            sorted_values[middle1]
            + sorted_values[middle2]
        ) / 2


# --------------------------------------------
# Calculate mode manually
# --------------------------------------------

def manual_mode(values):

    if len(values) == 0:
        return 0

    frequency = {}

    for value in values:

        if value in frequency:

            frequency[value] += 1

        else:

            frequency[value] = 1

    highest_frequency = 0

    mode_value = values[0]

    for value in frequency:

        if frequency[value] > highest_frequency:

            highest_frequency = frequency[value]

            mode_value = value

    return mode_value


# --------------------------------------------
# Mean Imputation
# --------------------------------------------

def mean_imputation(data, headers):

    new_data = []

    # Calculate mean for each numerical column
    column_means = {}

    for column_index in range(len(headers)):

        values = get_numeric_values(
            data,
            column_index
        )

        if len(values) > 0:

            column_means[column_index] = (
                manual_mean(values)
            )

    # Replace missing values
    for row in data:

        new_row = row.copy()

        for column_index in range(len(headers)):

            if column_index >= len(new_row):
                continue

            if is_missing(
                new_row[column_index]
            ):

                if column_index in column_means:

                    new_row[column_index] = str(
                        round(
                            column_means[column_index],
                            2
                        )
                    )

        new_data.append(new_row)

    return new_data


# --------------------------------------------
# Median Imputation
# --------------------------------------------

def median_imputation(data, headers):

    new_data = []

    column_medians = {}

    for column_index in range(len(headers)):

        values = get_numeric_values(
            data,
            column_index
        )

        if len(values) > 0:

            column_medians[column_index] = (
                manual_median(values)
            )

    for row in data:

        new_row = row.copy()

        for column_index in range(len(headers)):

            if column_index >= len(new_row):
                continue

            if is_missing(
                new_row[column_index]
            ):

                if column_index in column_medians:

                    new_row[column_index] = str(
                        round(
                            column_medians[column_index],
                            2
                        )
                    )

        new_data.append(new_row)

    return new_data


# --------------------------------------------
# Mode Imputation
# --------------------------------------------

def mode_imputation(data, headers):

    new_data = []

    column_modes = {}

    for column_index in range(len(headers)):

        values = get_numeric_values(
            data,
            column_index
        )

        if len(values) > 0:

            column_modes[column_index] = (
                manual_mode(values)
            )

    for row in data:

        new_row = row.copy()

        for column_index in range(len(headers)):

            if column_index >= len(new_row):
                continue

            if is_missing(
                new_row[column_index]
            ):

                if column_index in column_modes:

                    new_row[column_index] = str(
                        round(
                            column_modes[column_index],
                            2
                        )
                    )

        new_data.append(new_row)

    return new_data