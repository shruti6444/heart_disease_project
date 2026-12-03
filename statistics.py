# ============================================
# Manual Statistical Calculations
# ============================================


def calculate_mean(values):
    """Calculate mean manually."""

    if len(values) == 0:
        return 0

    total = 0

    for value in values:
        total += value

    mean = total / len(values)

    return mean


def calculate_median(values):
    """Calculate median manually."""

    if len(values) == 0:
        return 0

    # Make a copy
    sorted_values = values.copy()

    # Manual Bubble Sort
    n = len(sorted_values)

    for i in range(n):

        for j in range(0, n - i - 1):

            if sorted_values[j] > sorted_values[j + 1]:

                temp = sorted_values[j]

                sorted_values[j] = sorted_values[j + 1]

                sorted_values[j + 1] = temp

    # Calculate median
    n = len(sorted_values)

    if n % 2 == 1:

        middle_index = n // 2

        median = sorted_values[middle_index]

    else:

        middle1 = (n // 2) - 1

        middle2 = n // 2

        median = (
            sorted_values[middle1]
            + sorted_values[middle2]
        ) / 2

    return median


def calculate_mode(values):
    """Calculate mode manually."""

    if len(values) == 0:
        return []

    frequency = {}

    # Count frequency of each value
    for value in values:

        if value in frequency:

            frequency[value] += 1

        else:

            frequency[value] = 1

    # Find maximum frequency
    max_frequency = 0

    for value in frequency:

        if frequency[value] > max_frequency:

            max_frequency = frequency[value]

    # Find all modes
    modes = []

    for value in frequency:

        if frequency[value] == max_frequency:

            modes.append(value)

    return modes


def calculate_min(values):
    """Calculate minimum manually."""

    if len(values) == 0:
        return 0

    minimum = values[0]

    for value in values:

        if value < minimum:

            minimum = value

    return minimum


def calculate_max(values):
    """Calculate maximum manually."""

    if len(values) == 0:
        return 0

    maximum = values[0]

    for value in values:

        if value > maximum:

            maximum = value

    return maximum


def calculate_std(values):
    """Calculate population standard deviation manually."""

    if len(values) == 0:
        return 0

    # Step 1: Calculate mean
    mean = calculate_mean(values)

    # Step 2: Calculate squared differences
    total_squared_difference = 0

    for value in values:

        difference = value - mean

        squared_difference = difference * difference

        total_squared_difference += squared_difference

    # Step 3: Calculate variance
    variance = (
        total_squared_difference
        / len(values)
    )

    # Step 4: Calculate standard deviation
    standard_deviation = variance ** 0.5

    return standard_deviation