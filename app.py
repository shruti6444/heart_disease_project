import csv
import math
from pathlib import Path

import streamlit as st


st.set_page_config(
    page_title="Heart Disease Dataset Explorer",
    page_icon="♥",
    layout="wide"
)
st.markdown(
    """
    <style>
    .stApp { background: #FBFCFD; color: #17324D; }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #DCE5E9;
        padding: 1rem; border-radius: 0.75rem;
    }
    h1, h2, h3 { color: #17324D; }
    </style>
    """,
    unsafe_allow_html=True
)


def load_csv_manually(file_path):
    """Read the CSV with Python's csv module and validate every data row."""
    with open(file_path, "r", encoding="utf-8-sig", newline="") as source:
        sample = source.read(4096)
        if not sample.strip():
            raise ValueError("The CSV file is empty.")
        source.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(source, dialect=dialect, strict=True))

    if not rows or not rows[0]:
        raise ValueError("The CSV file does not have a header row.")

    headers = [header.strip() for header in rows[0]]
    if any(not header for header in headers):
        raise ValueError("The header row contains an empty column name.")
    if len(set(headers)) != len(headers):
        raise ValueError("The header row contains duplicate column names.")

    data = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or all(not value.strip() for value in row):
            continue
        if len(row) != len(headers):
            raise ValueError(
                f"Row {row_number} has {len(row)} fields; "
                f"expected {len(headers)}."
            )
        data.append([value.strip() for value in row])

    return headers, data


def is_missing(value):
    return value is None or str(value).strip().lower() in {
        "", "na", "n/a", "nan", "null", "none", "?", "-"
    }


def infer_column_types(headers, rows):
    numeric_columns = []
    categorical_columns = []

    for column_index, column in enumerate(headers):
        values = [
            row[column_index]
            for row in rows
            if column_index < len(row) and not is_missing(row[column_index])
        ]
        is_numeric = bool(values)
        for value in values:
            try:
                if not math.isfinite(float(value)):
                    is_numeric = False
                    break
            except ValueError:
                is_numeric = False
                break
        (numeric_columns if is_numeric else categorical_columns).append(column)

    return numeric_columns, categorical_columns


dataset_path = Path(__file__).resolve().with_name("heart.csv")
st.title("Heart Disease Dataset Explorer")
st.caption("Task 1 · CSV loading, column sorting and pagination")

try:
    headers, data = load_csv_manually(dataset_path)
except FileNotFoundError:
    st.error(f"Dataset not found: {dataset_path}")
    st.stop()
except (OSError, UnicodeError, csv.Error, ValueError) as error:
    st.error(f"Could not read the dataset: {error}")
    st.stop()

if not data:
    st.error("The CSV contains a header but no data records.")
    st.stop()

numeric_columns, categorical_columns = infer_column_types(headers, data)
missing_count = sum(
    1
    for row in data
    for value in row
    if is_missing(value)
)

metric_columns = st.columns(4)
metric_columns[0].metric("Records", len(data))
metric_columns[1].metric("Columns", len(headers))
metric_columns[2].metric("Numerical columns", len(numeric_columns))
metric_columns[3].metric("Categorical columns", len(categorical_columns))
st.caption(f"Target column: {('HeartDisease' if 'HeartDisease' in headers else 'not found')} · Missing cells: {missing_count}")

with st.expander("Column information", expanded=False):
    column_rows = []
    for column_index, column in enumerate(headers):
        values = [row[column_index] for row in data]
        column_rows.append({
            "Column": column,
            "Type": "Numerical" if column in numeric_columns else "Categorical",
            "Unique values": len(set(values)),
            "Missing values": sum(1 for value in values if is_missing(value))
        })
    st.dataframe(column_rows, width="stretch", hide_index=True)

st.subheader("Browse dataset")
sort_controls = st.columns([2, 1, 1])
with sort_controls[0]:
    sort_column = st.selectbox("Sort by column", headers)
with sort_controls[1]:
    sort_direction = st.selectbox("Sort order", ["Ascending", "Descending"])
with sort_controls[2]:
    rows_per_page = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)

sort_index = headers.index(sort_column)
is_numeric_sort = sort_column in numeric_columns
present_rows = [
    row for row in data
    if not is_missing(row[sort_index])
]
missing_rows = [
    row for row in data
    if is_missing(row[sort_index])
]
if is_numeric_sort:
    present_rows.sort(
        key=lambda row: float(row[sort_index]),
        reverse=sort_direction == "Descending"
    )
else:
    present_rows.sort(
        key=lambda row: row[sort_index].casefold(),
        reverse=sort_direction == "Descending"
    )
sorted_rows = present_rows + missing_rows

page_count = (len(sorted_rows) + rows_per_page - 1) // rows_per_page
page_number = st.number_input(
    "Page",
    min_value=1,
    max_value=page_count,
    value=1,
    step=1
)
start = (page_number - 1) * rows_per_page
page_rows = sorted_rows[start:start + rows_per_page]
st.dataframe(
    [dict(zip(headers, row)) for row in page_rows],
    width="stretch",
    hide_index=True
)
st.caption(
    f"Page {page_number} of {page_count} · showing records "
    f"{start + 1}–{min(start + rows_per_page, len(sorted_rows))} "
    f"of {len(sorted_rows)}"
)
