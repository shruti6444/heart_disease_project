import csv
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import streamlit as st

from categorical_encoding import one_hot_encode_categorical_columns
from correlation_analysis import (
    create_correlated_pair_figure,
    find_correlated_pairs,
    find_numeric_columns
)
from duplicate_rows import remove_duplicate_rows
from feature_engineering import add_cholesterol_maxhr_risk_factor


st.set_page_config(
    page_title="Correlated Feature Pairs",
    page_icon="🔗",
    layout="wide"
)

st.title("🔗 Correlated Feature Pairs")
st.write(
    "Manually computed Pearson correlations identify pairs that meet the "
    "selected absolute-correlation threshold. Scatterplots use Matplotlib "
    "scatter and line commands with a manually calculated least-squares trend."
)
st.caption(
    "Correlations describe linear association, not causation, and can be "
    "sensitive to outliers. Cholesterol and MaxHR values at or below zero "
    "are excluded as invalid measurements."
)

dataset_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "heart.csv"
)

try:
    with open(
        dataset_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as dataset_file:
        csv_rows = list(csv.reader(dataset_file))
except FileNotFoundError:
    st.error("heart.csv was not found beside app.py.")
    st.stop()

if not csv_rows:
    st.error("heart.csv is empty.")
    st.stop()

headers = csv_rows[0]
data = []

for row in csv_rows[1:]:
    if row and len(row) == len(headers):
        data.append(row)

if not data:
    st.error("No valid data rows were found in heart.csv.")
    st.stop()

loaded_record_count = len(data)
data, duplicate_records = remove_duplicate_rows(data)
one_hot_headers, one_hot_data, _ = one_hot_encode_categorical_columns(
    headers,
    data
)
headers = one_hot_headers
data = one_hot_data

try:
    headers, data, risk_factor_details = add_cholesterol_maxhr_risk_factor(
        headers,
        data
    )
except ValueError as error:
    st.warning(f"The derived risk_factor feature was not added: {error}")

numeric_columns = find_numeric_columns(headers, data)

loaded_column, duplicate_column, feature_column = st.columns(3)

with loaded_column:
    st.metric("Records Loaded", loaded_record_count)

with duplicate_column:
    st.metric("Exact Duplicates Removed", len(duplicate_records))

with feature_column:
    st.metric("Numerical Features", len(numeric_columns))

minimum_absolute_correlation = st.slider(
    "Minimum absolute Pearson correlation",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.05
)

correlated_pairs = find_correlated_pairs(
    headers,
    data,
    numeric_columns,
    minimum_absolute_correlation
)

if not correlated_pairs:
    st.info(
        "No non-constant feature pairs met this threshold. Try lowering it."
    )
    st.stop()

pair_display = []

for pair in correlated_pairs:
    pair_display.append({
        "Feature X": pair["feature_x"],
        "Feature Y": pair["feature_y"],
        "Pearson r": round(pair["correlation"], 4),
        "Absolute r": round(abs(pair["correlation"]), 4),
        "Pairwise Rows": pair["observations"]
    })

st.subheader(
    f"{len(correlated_pairs)} pairs meet |r| ≥ "
    f"{minimum_absolute_correlation:.2f}"
)
st.dataframe(
    pair_display,
    width="stretch",
    hide_index=True
)

maximum_plots = min(16, len(correlated_pairs))

if maximum_plots == 1:
    plot_count = 1
else:
    plot_count = st.slider(
        "Scatterplots to display (strongest pairs first)",
        min_value=1,
        max_value=maximum_plots,
        value=min(6, maximum_plots),
        step=1
    )

plot_figure = create_correlated_pair_figure(
    correlated_pairs,
    plot_count
)

if plot_figure is not None:
    st.pyplot(plot_figure, width="stretch")
    plt.close(plot_figure)
