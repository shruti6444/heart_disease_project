import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from missing_values import is_missing
from statistics import calculate_mean, calculate_median


COLORS = [
    "#287271",
    "#E76F51",
    "#457B9D",
    "#E9C46A",
    "#8A5A9E",
    "#6A994E"
]

MISSING_COLOR_START = "#FDE68A"
MISSING_COLOR_END = "#C2410C"
OBSERVED_COLOR = "#E8EEF2"


def _interpolate_hex_color(start_color, end_color, fraction):
    start = tuple(
        int(start_color[index:index + 2], 16)
        for index in (1, 3, 5)
    )
    end = tuple(
        int(end_color[index:index + 2], 16)
        for index in (1, 3, 5)
    )
    fraction = max(0, min(1, fraction))
    channels = [
        round(start[index] + (end[index] - start[index]) * fraction)
        for index in range(3)
    ]
    return "#{:02X}{:02X}{:02X}".format(*channels)


def create_missing_values_figure(headers, data):
    if not headers or not data:
        return None

    column_indexes = {
        column: index for index, column in enumerate(headers)
    }
    missing_counts = {column: 0 for column in headers}

    for row in data:
        for column, column_index in column_indexes.items():
            if (
                column_index >= len(row)
                or is_missing(row[column_index])
            ):
                missing_counts[column] += 1

    if not any(missing_counts.values()):
        return None

    row_count = len(data)
    column_count = len(headers)
    column_rates = {
        column: missing_counts[column] / row_count
        for column in headers
    }

    with plt.rc_context({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.labelcolor": "#263238",
        "axes.titlecolor": "#17324D",
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "font.size": 9
    }):
        figure, axis = plt.subplots(
            figsize=(max(10, min(18, column_count * 1.15)), 7)
        )

        for row_index, row in enumerate(data):
            for column_index, column in enumerate(headers):
                value_is_missing = (
                    column_index >= len(row)
                    or is_missing(row[column_index])
                )
                color = OBSERVED_COLOR

                if value_is_missing:
                    color = _interpolate_hex_color(
                        MISSING_COLOR_START,
                        MISSING_COLOR_END,
                        column_rates[column]
                    )

                axis.add_patch(Rectangle(
                    (column_index, row_index),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.35
                ))

        axis.set_xlim(0, column_count)
        axis.set_ylim(row_count, 0)
        axis.set_xticks([
            column_index + 0.5
            for column_index in range(column_count)
        ])
        axis.set_xticklabels(headers, rotation=45, ha="right")

        row_tick_step = max(1, math.ceil(row_count / 20))
        row_ticks = list(range(0, row_count, row_tick_step))
        axis.set_yticks([row_index + 0.5 for row_index in row_ticks])
        axis.set_yticklabels([str(row_index + 1) for row_index in row_ticks])
        axis.set_xlabel("Column")
        axis.set_ylabel("Record")
        axis.set_title(
            "Missing Values by Record and Column",
            fontweight="bold"
        )
        axis.tick_params(length=0)

        legend_handles = [
            Patch(facecolor=OBSERVED_COLOR, label="Observed"),
            Patch(
                facecolor=_interpolate_hex_color(
                    MISSING_COLOR_START,
                    MISSING_COLOR_END,
                    0.1
                ),
                label="Missing (lower column rate)"
            ),
            Patch(
                facecolor=_interpolate_hex_color(
                    MISSING_COLOR_START,
                    MISSING_COLOR_END,
                    0.5
                ),
                label="Missing (medium column rate)"
            ),
            Patch(
                facecolor=_interpolate_hex_color(
                    MISSING_COLOR_START,
                    MISSING_COLOR_END,
                    1
                ),
                label="Missing (higher column rate)"
            )
        ]
        axis.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False,
            title="Cell color"
        )
        figure.tight_layout()

    return figure


def _collect_numeric_values(headers, data, columns):
    values_by_column = {}

    for column in columns:
        column_index = headers.index(column)
        values = []

        for row in data:
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                value = float(row[column_index])
            except ValueError:
                continue

            if math.isfinite(value):
                values.append(value)

        if values:
            values_by_column[column] = values

    return values_by_column


def _calculate_bin_frequencies(values, bin_edges):
    bin_count = len(bin_edges) - 1
    frequencies = [0] * bin_count

    if bin_count <= 0:
        return frequencies

    minimum = bin_edges[0]
    maximum = bin_edges[-1]
    bin_width = (maximum - minimum) / bin_count

    for value in values:
        if value < minimum or value > maximum:
            continue

        if value == maximum:
            bin_index = bin_count - 1
        else:
            bin_index = int((value - minimum) / bin_width)

        if bin_index < 0:
            bin_index = 0
        elif bin_index >= bin_count:
            bin_index = bin_count - 1

        frequencies[bin_index] += 1

    return frequencies


def calculate_manual_histogram(values, bin_count):
    if bin_count < 1:
        raise ValueError("Histogram bin count must be at least one.")

    if not values:
        return [], []

    minimum = values[0]
    maximum = values[0]

    for value in values[1:]:
        if value < minimum:
            minimum = value
        if value > maximum:
            maximum = value

    if minimum == maximum:
        bin_edges = [minimum - 0.5, maximum + 0.5]
    else:
        bin_width = (maximum - minimum) / bin_count
        bin_edges = [
            minimum + index * bin_width
            for index in range(bin_count + 1)
        ]

    return bin_edges, _calculate_bin_frequencies(values, bin_edges)


def _is_discrete_column(column, values, category_mappings):
    if column in category_mappings:
        return True

    unique_values = set(values)
    return (
        len(unique_values) <= 10
        and all(value.is_integer() for value in unique_values)
    )


def _category_tick_labels(column, values, category_mappings):
    mapping = category_mappings.get(column, {})
    labels_by_code = {
        str(code): str(category)
        for category, code in mapping.items()
    }

    return [
        labels_by_code.get(str(int(value)), str(int(value)))
        for value in values
    ]


def _style_axes(axis):
    axis.set_facecolor("#F6F8FA")
    axis.grid(axis="y", color="#C9D2D9", alpha=0.55, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def create_distribution_figure(headers, data, numeric_columns, category_mappings):
    values_by_column = _collect_numeric_values(
        headers,
        data,
        numeric_columns
    )

    columns = list(values_by_column)

    if not columns:
        return None

    column_count = 3
    row_count = math.ceil(len(columns) / column_count)

    with plt.rc_context({
        "figure.facecolor": "white",
        "axes.labelcolor": "#263238",
        "axes.titlecolor": "#17324D",
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "font.size": 9
    }):
        figure, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(15, 4.1 * row_count),
            squeeze=False
        )

        for column_index, column in enumerate(columns):
            axis = axes[column_index // column_count][column_index % column_count]
            values = values_by_column[column]
            color = COLORS[column_index % len(COLORS)]
            _style_axes(axis)

            if _is_discrete_column(column, values, category_mappings):
                counts = {}

                for value in values:
                    counts[value] = counts.get(value, 0) + 1

                categories = sorted(counts)
                bars = axis.bar(
                    range(len(categories)),
                    [counts[value] for value in categories],
                    color=color,
                    edgecolor="white",
                    linewidth=0.8
                )
                axis.set_xticks(range(len(categories)))
                axis.set_xticklabels(
                    _category_tick_labels(
                        column,
                        categories,
                        category_mappings
                    ),
                    rotation=20,
                    ha="right"
                )
                axis.set_xlabel(
                    "Category"
                    if column in category_mappings
                    else "Value"
                )
                axis.set_ylabel("Record count")

                for bar, category in zip(bars, categories):
                    axis.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        str(counts[category]),
                        ha="center",
                        va="bottom",
                        fontsize=8
                    )

            else:
                bin_count = min(20, max(5, int(math.sqrt(len(values)))))
                bin_edges, frequencies = calculate_manual_histogram(
                    values,
                    bin_count
                )
                bin_centers = [
                    (bin_edges[index] + bin_edges[index + 1]) / 2
                    for index in range(len(frequencies))
                ]
                bin_widths = [
                    bin_edges[index + 1] - bin_edges[index]
                    for index in range(len(frequencies))
                ]
                bars = axis.bar(
                    bin_centers,
                    frequencies,
                    width=bin_widths,
                    align="center",
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    alpha=0.9
                )

                for bar, frequency in zip(bars, frequencies):
                    if frequency > 0:
                        axis.text(
                            bar.get_x() + bar.get_width() / 2,
                            frequency,
                            str(frequency),
                            ha="center",
                            va="bottom",
                            fontsize=7
                        )

                mean_value = calculate_mean(values)
                median_value = calculate_median(values)
                axis.axvline(
                    mean_value,
                    color="#D1495B",
                    linestyle="--",
                    linewidth=1.6,
                    label=f"Mean: {mean_value:.2f}"
                )
                axis.axvline(
                    median_value,
                    color="#264653",
                    linestyle=":",
                    linewidth=1.8,
                    label=f"Median: {median_value:.2f}"
                )
                axis.set_xlabel(column)
                axis.set_ylabel("Frequency")
                axis.legend(frameon=False, fontsize=8)
                axis.text(
                    0.98,
                    0.96,
                    f"n = {len(values)}",
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "facecolor": "white",
                        "edgecolor": "#C9D2D9",
                        "alpha": 0.9
                    }
                )

            axis.set_title(column, fontweight="bold")

        for unused_index in range(len(columns), row_count * column_count):
            axes[unused_index // column_count][unused_index % column_count].set_visible(False)

        figure.suptitle(
            "Numerical Column Distributions",
            fontsize=16,
            fontweight="bold",
            color="#17324D"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.97))

    return figure


def create_outcome_comparison_figure(
    headers,
    data,
    numeric_columns,
    category_mappings,
    target_column="HeartDisease"
):
    if target_column not in headers:
        return None

    target_index = headers.index(target_column)
    feature_columns = [
        column for column in numeric_columns
        if column != target_column
    ]
    values_by_column = _collect_numeric_values(
        headers,
        data,
        feature_columns
    )
    feature_columns = list(values_by_column)

    if not feature_columns:
        return None

    grouped_values = {}
    target_counts = {}

    for row in data:
        if target_index >= len(row) or is_missing(row[target_index]):
            continue

        target_value = row[target_index]
        target_counts[target_value] = target_counts.get(target_value, 0) + 1

        if target_value not in grouped_values:
            grouped_values[target_value] = {
                column: [] for column in feature_columns
            }

        for column in feature_columns:
            column_index = headers.index(column)
            if column_index >= len(row) or is_missing(row[column_index]):
                continue

            try:
                grouped_values[target_value][column].append(
                    float(row[column_index])
                )
            except ValueError:
                continue

    target_values = list(grouped_values)

    if not target_values:
        return None

    try:
        target_values.sort(key=float)
    except ValueError:
        target_values.sort()

    column_count = 3
    row_count = math.ceil(len(feature_columns) / column_count)

    with plt.rc_context({
        "figure.facecolor": "white",
        "axes.labelcolor": "#263238",
        "axes.titlecolor": "#17324D",
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "font.size": 9
    }):
        figure, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(15, 4.1 * row_count),
            squeeze=False
        )

        for column_index, column in enumerate(feature_columns):
            axis = axes[column_index // column_count][column_index % column_count]
            _style_axes(axis)
            combined_values = values_by_column[column]
            is_discrete = _is_discrete_column(
                column,
                combined_values,
                category_mappings
            )

            if is_discrete:
                categories = sorted(set(combined_values))
                bar_width = 0.8 / len(target_values)
                positions = list(range(len(categories)))

                for group_index, target_value in enumerate(target_values):
                    group_values = grouped_values[target_value][column]
                    counts = {}

                    for value in group_values:
                        counts[value] = counts.get(value, 0) + 1

                    denominator = len(group_values)
                    percentages = [
                        100 * counts.get(category, 0) / denominator
                        if denominator
                        else 0
                        for category in categories
                    ]
                    offsets = [
                        position - 0.4 + bar_width / 2 + group_index * bar_width
                        for position in positions
                    ]
                    bars = axis.bar(
                        offsets,
                        percentages,
                        width=bar_width,
                        color=COLORS[group_index % len(COLORS)],
                        edgecolor="white"
                    )

                    for bar, percentage in zip(bars, percentages):
                        if percentage > 0:
                            axis.text(
                                bar.get_x() + bar.get_width() / 2,
                                percentage,
                                f"{percentage:.0f}%",
                                ha="center",
                                va="bottom",
                                fontsize=7
                            )

                axis.set_xticks(positions)
                axis.set_xticklabels(
                    _category_tick_labels(
                        column,
                        categories,
                        category_mappings
                    ),
                    rotation=20,
                    ha="right"
                )
                axis.set_ylabel("Share within outcome (%)")
                axis.set_ylim(0, 105)

            else:
                all_values = []

                for target_value in target_values:
                    all_values.extend(grouped_values[target_value][column])

                if not all_values:
                    axis.text(
                        0.5,
                        0.5,
                        "No values by outcome",
                        transform=axis.transAxes,
                        ha="center",
                        va="center",
                        color="#5B6573"
                    )
                    axis.set_xlabel(column)
                    axis.set_title(column, fontweight="bold")
                    continue

                bin_count = min(20, max(5, int(math.sqrt(len(all_values)))))
                bin_edges, _ = calculate_manual_histogram(
                    all_values,
                    bin_count
                )
                bin_centers = [
                    (bin_edges[index] + bin_edges[index + 1]) / 2
                    for index in range(len(bin_edges) - 1)
                ]
                bin_widths = [
                    bin_edges[index + 1] - bin_edges[index]
                    for index in range(len(bin_edges) - 1)
                ]

                for group_index, target_value in enumerate(target_values):
                    group_values = grouped_values[target_value][column]
                    if not group_values:
                        continue

                    frequencies = _calculate_bin_frequencies(
                        group_values,
                        bin_edges
                    )
                    denominator = len(group_values)
                    percentages = [
                        100 * frequency / denominator
                        for frequency in frequencies
                    ]
                    group_width = 0.8 / len(target_values)
                    offsets = [
                        center
                        - width / 2
                        + group_width * (group_index + 0.5)
                        for center, width in zip(bin_centers, bin_widths)
                    ]
                    axis.bar(
                        offsets,
                        percentages,
                        width=[
                            group_width * width
                            for width in bin_widths
                        ],
                        color=COLORS[group_index % len(COLORS)],
                        edgecolor="white"
                    )

                axis.set_ylabel("Within-outcome frequency (%)")

            axis.set_xlabel(column)
            axis.set_title(column, fontweight="bold")

        for unused_index in range(len(feature_columns), row_count * column_count):
            axes[unused_index // column_count][unused_index % column_count].set_visible(False)

        legend_handles = [
            Patch(
                facecolor=COLORS[group_index % len(COLORS)],
                label=(
                    f"{target_column} = {target_value} "
                    f"(n={target_counts[target_value]})"
                )
            )
            for group_index, target_value in enumerate(target_values)
        ]
        figure.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=len(legend_handles),
            frameon=False
        )
        figure.suptitle(
            "Feature Distributions by Heart Disease Outcome",
            fontsize=16,
            fontweight="bold",
            color="#17324D",
            y=1
        )
        figure.tight_layout(rect=(0, 0, 1, 0.9))

    return figure
