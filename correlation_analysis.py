import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from missing_values import is_missing


def calculate_pearson_correlation(x_values, y_values):
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None

    count = len(x_values)
    mean_x = 0
    mean_y = 0

    for index in range(count):
        mean_x += x_values[index]
        mean_y += y_values[index]

    mean_x /= count
    mean_y /= count

    covariance_total = 0
    x_variance_total = 0
    y_variance_total = 0

    for index in range(count):
        difference_x = x_values[index] - mean_x
        difference_y = y_values[index] - mean_y

        covariance_total += difference_x * difference_y
        x_variance_total += difference_x * difference_x
        y_variance_total += difference_y * difference_y

    denominator = math.sqrt(
        x_variance_total * y_variance_total
    )

    if denominator == 0:
        return None

    correlation = covariance_total / denominator
    return max(-1, min(1, correlation))


def calculate_linear_trendline(x_values, y_values):
    if len(x_values) != len(y_values) or len(x_values) < 2:
        return None

    count = len(x_values)
    mean_x = 0
    mean_y = 0

    for index in range(count):
        mean_x += x_values[index]
        mean_y += y_values[index]

    mean_x /= count
    mean_y /= count

    numerator = 0
    denominator = 0

    for index in range(count):
        difference_x = x_values[index] - mean_x
        numerator += difference_x * (y_values[index] - mean_y)
        denominator += difference_x * difference_x

    if denominator == 0:
        return None

    slope = numerator / denominator
    intercept = mean_y - slope * mean_x
    return slope, intercept


def find_numeric_columns(headers, data):
    numeric_columns = []

    for column_index, column in enumerate(headers):
        has_numeric_value = False
        is_numeric = True

        for row in data:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                value = float(row[column_index])
            except ValueError:
                is_numeric = False
                break

            if math.isfinite(value):
                has_numeric_value = True

        if is_numeric and has_numeric_value:
            numeric_columns.append(column)

    return numeric_columns


def _read_numeric_value(row, column_index, column_name):
    if column_index >= len(row) or is_missing(row[column_index]):
        return None

    try:
        value = float(row[column_index])
    except ValueError:
        return None

    if not math.isfinite(value):
        return None

    normalized_name = str(column_name).strip().lower()

    if normalized_name in {"chol", "cholesterol", "maxhr", "thalach"}:
        if value <= 0:
            return None

    return value


def find_correlated_pairs(
    headers,
    data,
    numeric_columns,
    minimum_absolute_correlation
):
    if not 0 <= minimum_absolute_correlation <= 1:
        raise ValueError("Correlation threshold must be between 0 and 1.")

    correlated_pairs = []

    for first_index in range(len(numeric_columns)):
        feature_x = numeric_columns[first_index]
        column_x = headers.index(feature_x)

        for second_index in range(first_index + 1, len(numeric_columns)):
            feature_y = numeric_columns[second_index]
            column_y = headers.index(feature_y)
            x_values = []
            y_values = []

            for row in data:
                value_x = _read_numeric_value(
                    row,
                    column_x,
                    feature_x
                )
                value_y = _read_numeric_value(
                    row,
                    column_y,
                    feature_y
                )

                if value_x is None or value_y is None:
                    continue

                x_values.append(value_x)
                y_values.append(value_y)

            correlation = calculate_pearson_correlation(
                x_values,
                y_values
            )

            if correlation is None:
                continue

            if (
                abs(correlation) < minimum_absolute_correlation
                and not math.isclose(
                    abs(correlation),
                    minimum_absolute_correlation,
                    abs_tol=1e-12
                )
            ):
                continue

            correlated_pairs.append({
                "feature_x": feature_x,
                "feature_y": feature_y,
                "correlation": correlation,
                "observations": len(x_values),
                "x_values": x_values,
                "y_values": y_values
            })

    correlated_pairs.sort(
        key=lambda pair: abs(pair["correlation"]),
        reverse=True
    )
    return correlated_pairs


def create_correlated_pair_figure(correlated_pairs, plot_count):
    pairs_to_plot = correlated_pairs[:plot_count]

    if not pairs_to_plot:
        return None

    column_count = 2
    row_count = math.ceil(len(pairs_to_plot) / column_count)
    colors = ["#287271", "#E76F51", "#457B9D", "#8A5A9E"]

    with plt.rc_context({
        "figure.facecolor": "white",
        "axes.facecolor": "#F6F8FA",
        "axes.labelcolor": "#263238",
        "axes.titlecolor": "#17324D",
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "font.size": 9
    }):
        figure, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(12, 4.5 * row_count),
            squeeze=False
        )

        for pair_index, pair in enumerate(pairs_to_plot):
            axis = axes[pair_index // column_count][pair_index % column_count]
            x_values = pair["x_values"]
            y_values = pair["y_values"]
            color = colors[pair_index % len(colors)]

            axis.scatter(
                x_values,
                y_values,
                s=30,
                color=color,
                alpha=0.68,
                edgecolors="white",
                linewidths=0.5
            )

            trendline = calculate_linear_trendline(x_values, y_values)

            if trendline is not None:
                slope, intercept = trendline
                minimum_x = min(x_values)
                maximum_x = max(x_values)
                axis.plot(
                    [minimum_x, maximum_x],
                    [
                        slope * minimum_x + intercept,
                        slope * maximum_x + intercept
                    ],
                    color="#D1495B",
                    linewidth=2,
                    label="Least-squares trend"
                )
                axis.legend(frameon=False, loc="best")

            axis.set_title(
                f"{pair['feature_x']} vs {pair['feature_y']}",
                fontweight="bold"
            )
            axis.set_xlabel(pair["feature_x"])
            axis.set_ylabel(pair["feature_y"])
            axis.grid(color="#C9D2D9", alpha=0.5, linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.text(
                0.03,
                0.97,
                f"Pearson r = {pair['correlation']:.3f}\nn = {pair['observations']}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "white",
                    "edgecolor": "#C9D2D9",
                    "alpha": 0.9
                }
            )

        for unused_index in range(
            len(pairs_to_plot),
            row_count * column_count
        ):
            axes[unused_index // column_count][unused_index % column_count].set_visible(False)

        figure.suptitle(
            "Scatterplots for Highly Correlated Feature Pairs",
            fontsize=15,
            fontweight="bold",
            color="#17324D"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.96))

    return figure
