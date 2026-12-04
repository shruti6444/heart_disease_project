import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from feature_scaling import calculate_manual_quartiles
from missing_values import is_missing


def _read_feature_value(row, column_index, column):
    if column_index >= len(row) or is_missing(row[column_index]):
        return None

    try:
        value = float(row[column_index])
    except ValueError:
        return None

    if not math.isfinite(value):
        return None

    if str(column).strip().lower() in {
        "chol",
        "cholesterol",
        "maxhr",
        "thalach"
    } and value <= 0:
        return None

    return value


def analyze_feature_outliers(
    headers,
    data,
    numeric_columns,
    categorical_columns=None,
    target_column="HeartDisease"
):
    categorical_columns = set(categorical_columns or [])
    feature_results = []

    for column in numeric_columns:
        if column in categorical_columns or column == target_column:
            continue

        column_index = headers.index(column)
        feature_values = []

        for record_index, row in enumerate(data):
            value = _read_feature_value(row, column_index, column)
            if value is not None:
                feature_values.append((record_index + 1, value))

        unique_values = set(
            value for record_number, value in feature_values
        )

        if len(unique_values) <= 2:
            continue

        values = [
            value for record_number, value in feature_values
        ]
        quartiles = calculate_manual_quartiles(values)
        q1 = quartiles["q1"]
        median = quartiles["median"]
        q3 = quartiles["q3"]
        interquartile_range = q3 - q1
        lower_fence = q1 - 1.5 * interquartile_range
        upper_fence = q3 + 1.5 * interquartile_range
        lower_whisker = None
        upper_whisker = None
        outliers = []

        for record_number, value in feature_values:
            if value < lower_fence or value > upper_fence:
                outliers.append({
                    "Record": record_number,
                    "Feature": column,
                    "Value": value,
                    "Lower Fence": lower_fence,
                    "Upper Fence": upper_fence
                })
            else:
                if lower_whisker is None or value < lower_whisker:
                    lower_whisker = value
                if upper_whisker is None or value > upper_whisker:
                    upper_whisker = value

        feature_results.append({
            "feature": column,
            "values": values,
            "q1": q1,
            "median": median,
            "q3": q3,
            "iqr": interquartile_range,
            "lower_fence": lower_fence,
            "upper_fence": upper_fence,
            "lower_whisker": lower_whisker,
            "upper_whisker": upper_whisker,
            "outliers": outliers
        })

    return feature_results


def create_manual_boxplot_figure(feature_results):
    if not feature_results:
        return None

    column_count = 2
    row_count = math.ceil(len(feature_results) / column_count)

    with plt.rc_context({
        "figure.facecolor": "white",
        "axes.facecolor": "#F6F8FA",
        "axes.labelcolor": "#263238",
        "axes.titlecolor": "#17324D",
        "ytick.color": "#263238",
        "font.size": 9
    }):
        figure, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(12, 4.5 * row_count),
            squeeze=False
        )

        for result_index, result in enumerate(feature_results):
            axis = axes[result_index // column_count][result_index % column_count]
            q1 = result["q1"]
            median = result["median"]
            q3 = result["q3"]
            lower_whisker = result["lower_whisker"]
            upper_whisker = result["upper_whisker"]
            box_left = 0.7
            box_right = 1.3
            box_width = box_right - box_left

            if result["iqr"] > 0:
                axis.add_patch(Rectangle(
                    (box_left, q1),
                    box_width,
                    result["iqr"],
                    facecolor="#8ECAE6",
                    edgecolor="#287271",
                    linewidth=1.5,
                    alpha=0.8
                ))
            else:
                axis.plot(
                    [box_left, box_right],
                    [q1, q3],
                    color="#287271",
                    linewidth=3
                )

            axis.plot(
                [box_left, box_right],
                [median, median],
                color="#17324D",
                linewidth=2
            )

            if lower_whisker is not None:
                axis.plot(
                    [1, 1],
                    [lower_whisker, q1],
                    color="#287271",
                    linewidth=1.5
                )
                axis.plot(
                    [0.85, 1.15],
                    [lower_whisker, lower_whisker],
                    color="#287271",
                    linewidth=1.5
                )

            if upper_whisker is not None:
                axis.plot(
                    [1, 1],
                    [q3, upper_whisker],
                    color="#287271",
                    linewidth=1.5
                )
                axis.plot(
                    [0.85, 1.15],
                    [upper_whisker, upper_whisker],
                    color="#287271",
                    linewidth=1.5
                )

            outlier_values = result["outliers"]

            if outlier_values:
                jittered_positions = [
                    1 + ((index % 7) - 3) * 0.035
                    for index in range(len(outlier_values))
                ]
                axis.scatter(
                    jittered_positions,
                    [outlier["Value"] for outlier in outlier_values],
                    color="#D1495B",
                    edgecolors="white",
                    linewidths=0.5,
                    s=30,
                    zorder=3,
                    label="Outside 1.5×IQR fences"
                )
                axis.legend(frameon=False, loc="best", fontsize=8)

            axis.set_xlim(0.35, 1.65)
            axis.set_xticks([])
            axis.set_ylabel(result["feature"])
            axis.set_title(result["feature"], fontweight="bold")
            axis.grid(axis="y", color="#C9D2D9", alpha=0.5, linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.text(
                0.03,
                0.97,
                (
                    f"Q1: {q1:.2f}  Median: {median:.2f}  Q3: {q3:.2f}\n"
                    f"IQR: {result['iqr']:.2f}\n"
                    f"Fences: [{result['lower_fence']:.2f}, "
                    f"{result['upper_fence']:.2f}]\n"
                    f"Outliers: {len(outlier_values)}"
                ),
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
            len(feature_results),
            row_count * column_count
        ):
            axes[unused_index // column_count][unused_index % column_count].set_visible(False)

        figure.suptitle(
            "Manual Box Plots and 1.5×IQR Outlier Fences",
            fontsize=15,
            fontweight="bold",
            color="#17324D"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.96))

    return figure
