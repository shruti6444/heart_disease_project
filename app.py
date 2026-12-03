import streamlit as st
import csv
import math
import os

from statistics import (
    calculate_mean,
    calculate_median,
    calculate_mode,
    calculate_min,
    calculate_max,
    calculate_std
)
from missing_values import (
    find_missing_values,
    mean_imputation,
    median_imputation,
    mode_imputation
)

# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Heart Disease Dataset",
    page_icon="❤️",
    layout="wide"
)


# ============================================
# TITLE
# ============================================

st.title("❤️ Heart Disease Dataset Analysis")

st.write(
    "Dataset loading, sorting, pagination and "
    "manual summary statistics."
)


# ============================================
# DATASET LOADING FUNCTION
# ============================================

def load_dataset(file_path, delimiter=","):

    data = []

    try:

        with open(
            file_path,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.reader(
                file,
                delimiter=delimiter
            )

            rows = list(reader)

            if len(rows) == 0:

                return [], []

            headers = rows[0]

            for row in rows[1:]:

                # Ignore empty rows
                if len(row) == 0:
                    continue

                # Only accept rows with correct number of columns
                if len(row) == len(headers):

                    data.append(row)

            return headers, data

    except FileNotFoundError:

        return [], []


# ============================================
# DATASET FILE
# ============================================

file_path = "heart.csv"


# ============================================
# CHECK FILE
# ============================================

if not os.path.exists(file_path):

    st.error(
        "❌ heart.csv file was not found."
    )

    st.info(
        "Please place heart.csv in the same "
        "folder as app.py."
    )

    st.stop()


# ============================================
# LOAD DATASET
# ============================================

headers, data = load_dataset(
    file_path,
    delimiter=","
)


# ============================================
# CHECK DATA
# ============================================

if len(data) == 0:

    st.error(
        "❌ Dataset is empty or could not be loaded."
    )

    st.stop()


# ============================================
# SUCCESS MESSAGE
# ============================================

st.success(
    "✅ Heart disease dataset loaded successfully!"
)

# ============================================
# MISSING VALUE ANALYSIS
# ============================================

st.divider()

st.header("🔍 Missing Value Analysis")

st.write(
    "Missing values are identified manually without "
    "using Pandas .isna() or .dropna()."
)


# --------------------------------------------
# Find Missing Values
# --------------------------------------------

missing_counts = find_missing_values(
    headers,
    data
)


# --------------------------------------------
# Display Missing Values
# --------------------------------------------

missing_display = []

total_missing = 0

for column in headers:

    count = missing_counts[column]

    total_missing += count

    missing_display.append({
        "Column": column,
        "Missing Values": count
    })


st.dataframe(
    missing_display,
    use_container_width=True,
    hide_index=True
)


st.metric(
    "Total Missing Values",
    total_missing
)


# ============================================
# IMPUTATION TECHNIQUES
# ============================================

st.subheader("🛠️ Multiple Imputation Techniques")


imputation_method = st.selectbox(
    "Select Imputation Method",
    [
        "Mean Imputation",
        "Median Imputation",
        "Mode Imputation"
    ]
)


# --------------------------------------------
# Apply Selected Method
# --------------------------------------------

if imputation_method == "Mean Imputation":

    imputed_data = mean_imputation(
        data,
        headers
    )

    justification = (
        "Mean imputation is simple and suitable "
        "when numerical data is approximately "
        "normally distributed and does not contain "
        "significant outliers."
    )


elif imputation_method == "Median Imputation":

    imputed_data = median_imputation(
        data,
        headers
    )

    justification = (
        "Median imputation is more robust to "
        "outliers and skewed numerical data. "
        "Therefore, it is generally preferred "
        "when extreme values are present."
    )


else:

    imputed_data = mode_imputation(
        data,
        headers
    )

    justification = (
        "Mode imputation is suitable for categorical "
        "or discrete variables because it replaces "
        "missing values with the most frequently "
        "occurring value."
    )


# --------------------------------------------
# Display Selected Method
# --------------------------------------------

st.success(
    f"Selected Method: {imputation_method}"
)


st.info(
    f"**Method Justification:** {justification}"
)


# ============================================
# SHOW IMPUTED DATA
# ============================================

st.subheader(
    "📋 Dataset After Imputation"
)


display_imputed_data = []


for row in imputed_data:

    row_dictionary = {}

    for i in range(len(headers)):

        row_dictionary[
            headers[i]
        ] = row[i]

    display_imputed_data.append(
        row_dictionary
    )


st.dataframe(
    display_imputed_data,
    use_container_width=True,
    hide_index=True
)

# ============================================
# DATASET INFORMATION
# ============================================

st.subheader("📌 Dataset Information")


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Total Records",
        len(data)
    )


with col2:

    st.metric(
        "Total Columns",
        len(headers)
    )


with col3:

    st.metric(
        "Dataset Size",
        f"{len(data)} rows"
    )


# ============================================
# SUMMARY STATISTICS
# ============================================

st.divider()

st.header("📊 Summary Statistics")

st.write(
    "Statistics are calculated manually without "
    "using Pandas, NumPy or built-in statistical "
    "functions."
)


# ============================================
# FIND NUMERICAL COLUMNS
# ============================================

numeric_columns = []


for column_index in range(len(headers)):

    is_numeric = True

    for row in data:

        try:

            float(row[column_index])

        except ValueError:

            is_numeric = False

            break

    if is_numeric:

        numeric_columns.append(
            headers[column_index]
        )


# ============================================
# DISPLAY STATISTICS
# ============================================

if len(numeric_columns) > 0:

    selected_column = st.selectbox(
        "Select a numerical column",
        numeric_columns
    )


    selected_index = headers.index(
        selected_column
    )


    # Convert values to numbers

    values = []


    for row in data:

        try:

            value = float(
                row[selected_index]
            )

            values.append(value)

        except ValueError:

            pass


    # ----------------------------------------
    # MANUAL CALCULATIONS
    # ----------------------------------------

    mean_value = calculate_mean(values)

    median_value = calculate_median(values)

    mode_values = calculate_mode(values)

    minimum_value = calculate_min(values)

    maximum_value = calculate_max(values)

    standard_deviation = calculate_std(values)


    # ========================================
    # DISPLAY STATISTICS
    # ========================================

    st.subheader(
        f"Statistics for: {selected_column}"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Mean",
            f"{mean_value:.2f}"
        )

        st.metric(
            "Median",
            f"{median_value:.2f}"
        )


    with col2:

        if len(mode_values) == 1:

            mode_text = f"{mode_values[0]:.2f}"

        else:

            mode_text = ", ".join(
                f"{value:.2f}"
                for value in mode_values
            )

        st.metric(
            "Mode",
            mode_text
        )

        st.metric(
            "Minimum",
            f"{minimum_value:.2f}"
        )


    with col3:

        st.metric(
            "Maximum",
            f"{maximum_value:.2f}"
        )

        st.metric(
            "Std. Deviation",
            f"{standard_deviation:.2f}"
        )


else:

    st.warning(
        "No numerical columns were found."
    )


# ============================================
# SORTING
# ============================================

st.divider()

st.header("🔃 Sort Dataset")


sort_column = st.selectbox(
    "Select column for sorting",
    headers
)


sort_order = st.radio(
    "Select sorting order",
    [
        "Ascending",
        "Descending"
    ],
    horizontal=True
)


sort_index = headers.index(
    sort_column
)


# Create a copy
sorted_data = data.copy()


# ============================================
# MANUAL SORTING
# ============================================

# Check whether column is numerical

is_numeric_column = True


for row in sorted_data:

    try:

        float(row[sort_index])

    except ValueError:

        is_numeric_column = False

        break


# Numerical sorting

if is_numeric_column:

    n = len(sorted_data)

    for i in range(n):

        for j in range(
            0,
            n - i - 1
        ):

            value1 = float(
                sorted_data[j][sort_index]
            )

            value2 = float(
                sorted_data[j + 1][sort_index]
            )


            should_swap = False


            if sort_order == "Ascending":

                if value1 > value2:

                    should_swap = True

            else:

                if value1 < value2:

                    should_swap = True


            if should_swap:

                temp = sorted_data[j]

                sorted_data[j] = (
                    sorted_data[j + 1]
                )

                sorted_data[j + 1] = temp


# Text sorting

else:

    n = len(sorted_data)

    for i in range(n):

        for j in range(
            0,
            n - i - 1
        ):

            value1 = (
                sorted_data[j][sort_index]
                .lower()
            )

            value2 = (
                sorted_data[j + 1][sort_index]
                .lower()
            )


            should_swap = False


            if sort_order == "Ascending":

                if value1 > value2:

                    should_swap = True

            else:

                if value1 < value2:

                    should_swap = True


            if should_swap:

                temp = sorted_data[j]

                sorted_data[j] = (
                    sorted_data[j + 1]
                )

                sorted_data[j + 1] = temp


# ============================================
# PAGINATION
# ============================================

st.divider()

st.header("📄 Dataset")


rows_per_page = st.selectbox(
    "Rows per page",
    [5, 10, 20, 50],
    index=1
)


total_records = len(sorted_data)


total_pages = math.ceil(
    total_records / rows_per_page
)


page_number = st.number_input(
    "Page Number",
    min_value=1,
    max_value=total_pages,
    value=1,
    step=1
)


# ============================================
# GET CURRENT PAGE
# ============================================

start_index = (
    (page_number - 1)
    * rows_per_page
)


end_index = (
    start_index
    + rows_per_page
)


page_data = sorted_data[
    start_index:end_index
]


# ============================================
# CONVERT TO DISPLAY FORMAT
# ============================================

display_data = []


for row in page_data:

    row_dictionary = {}

    for i in range(len(headers)):

        row_dictionary[
            headers[i]
        ] = row[i]

    display_data.append(
        row_dictionary
    )


# ============================================
# DISPLAY DATASET
# ============================================

st.dataframe(
    display_data,
    use_container_width=True,
    hide_index=True
)


# ============================================
# PAGINATION INFORMATION
# ============================================

st.write(
    f"**Page {page_number} of {total_pages}**"
)


st.write(
    f"Showing rows "
    f"{start_index + 1} to "
    f"{min(end_index, total_records)} "
    f"of {total_records}"
)