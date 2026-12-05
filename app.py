import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
    is_missing,
    mean_imputation,
    median_imputation,
    mode_imputation
)
from categorical_encoding import one_hot_encode_categorical_columns
from duplicate_rows import remove_duplicate_rows
from data_visualization import (
    create_distribution_figure,
    create_missing_values_figure,
    create_outcome_comparison_figure
)
from feature_scaling import robust_scale_features
from feature_engineering import add_cholesterol_maxhr_risk_factor
from csv_storage import write_csv_file
from outlier_analysis import (
    analyze_feature_outliers,
    create_manual_boxplot_figure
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
    "Dataset loading, categorical encoding, sorting, "
    "pagination and manual summary statistics."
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

file_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "heart.csv"
)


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
# DUPLICATE ROW CHECK AND REMOVAL
# ============================================

st.divider()

st.header("🧹 Duplicate Row Check and Removal")

st.write(
    "Rows are compared field-by-field across every column. "
    "Only exact duplicate records are removed; the first occurrence is kept."
)

loaded_record_count = len(data)
data, duplicate_records = remove_duplicate_rows(data)
duplicate_count = len(duplicate_records)

loaded_col, duplicate_col, remaining_col = st.columns(3)

with loaded_col:
    st.metric("Records Loaded", loaded_record_count)

with duplicate_col:
    st.metric("Exact Duplicate Rows Removed", duplicate_count)

with remaining_col:
    st.metric("Records Remaining", len(data))

if duplicate_records:
    duplicate_display = []

    for duplicate in duplicate_records:
        row_dictionary = {
            "Duplicate Record": duplicate["record_number"],
            "Matches First Record": duplicate["matches_record_number"]
        }

        for column_index, column in enumerate(headers):
            row_dictionary[column] = duplicate["values"][column_index]

        duplicate_display.append(row_dictionary)

    st.subheader("Removed Duplicate Records")
    st.dataframe(
        duplicate_display,
        width="stretch",
        hide_index=True
    )
else:
    st.info("No exact duplicate rows were found.")

st.markdown(
    "**Impact on data integrity and machine learning:** Exact duplicates can "
    "overweight repeated observations, skew summary statistics and class "
    "frequencies, and cause train/test leakage that makes evaluation scores "
    "look better than they generalize. Removing them reduces those risks. "
    "However, identical rows may represent distinct real patients or events; "
    "confirm that exact duplicates are accidental before using this dataset "
    "for a study. This check does not identify near-duplicates or repeated "
    "patients with differing measurements."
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
    width="stretch",
    hide_index=True
)


st.metric(
    "Total Missing Values",
    total_missing
)

missing_values_figure = create_missing_values_figure(headers, data)
if missing_values_figure is not None:
    st.write(
        "Each record/column cell is drawn manually. Missing-cell colors use "
        "a custom gradient based on the column's missing-value rate."
    )
    st.pyplot(missing_values_figure, width="stretch")
    plt.close(missing_values_figure)
else:
    st.info("No missing values are present to visualize.")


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
    width="stretch",
    hide_index=True
)

# ============================================
# CATEGORICAL DATA ENCODING
# ============================================

st.divider()

st.header("🔢 Manual One-Hot Encoding")

st.write(
    "Each observed category gets a manually generated binary column. "
    "Numeric columns remain unchanged and missing categories become all-zero "
    "indicator values. Pass the returned mapping with future data; unseen "
    "categories are added as new columns without changing existing mappings."
)

one_hot_headers, one_hot_data, one_hot_mappings = one_hot_encode_categorical_columns(
    headers,
    imputed_data
)

if one_hot_mappings:

    mapping_display = []

    for column, mapping in one_hot_mappings.items():
        for category, dummy_column in mapping.items():
            mapping_display.append({
                "Source Column": column,
                "Category": category,
                "One-Hot Column": dummy_column
            })

    st.subheader("Category-to-Column Mapping")

    st.dataframe(
        mapping_display,
        width="stretch",
        hide_index=True
    )

    encoded_display_data = []

    for row in one_hot_data:
        row_dictionary = {}

        for i in range(len(one_hot_headers)):
            row_dictionary[one_hot_headers[i]] = row[i]

        encoded_display_data.append(row_dictionary)

    st.subheader("Dataset with One-Hot Encoded Categories")

    st.dataframe(
        encoded_display_data,
        width="stretch",
        hide_index=True
    )

else:

    st.info("No categorical columns were found.")

headers = one_hot_headers
data = one_hot_data
category_mappings = {}

for mapping in one_hot_mappings.values():
    for dummy_column in mapping.values():
        category_mappings[dummy_column] = {
            "No": 0,
            "Yes": 1
        }

# ============================================
# CHOLESTEROL / MAX HEART RATE FEATURE
# ============================================

st.divider()
st.header("🧪 Engineered Cardiovascular Feature")
st.write(
    "This exploratory score combines high cholesterol percentile, low "
    "maximum-heart-rate percentile, and their interaction. Percentiles use "
    "mid-ranks among rows with both measurements. Nonpositive measurements "
    "are treated as unavailable."
)
st.latex(
    r"\text{risk\_factor} = 0.40C + 0.40(100-H) "
    r"+ 0.20\frac{C(100-H)}{100}"
)
st.caption(
    "C is the cholesterol percentile and H is the MaxHR percentile. "
    "The interaction raises the score when high cholesterol and low MaxHR "
    "occur together. This dataset-relative feature is not clinically "
    "validated and is not a diagnosis or medical risk estimate."
)

try:
    headers, data, risk_factor_details = add_cholesterol_maxhr_risk_factor(
        headers,
        data
    )

    scored_count = 0

    for detail in risk_factor_details:
        if detail["risk_factor"] is not None:
            scored_count += 1

    risk_col, missing_risk_col = st.columns(2)

    with risk_col:
        st.metric("Records Scored", scored_count)

    with missing_risk_col:
        st.metric(
            "Records Missing/Invalid Inputs",
            len(data) - scored_count
        )

    st.caption(
        "Showing the first 20 rows of percentile and interaction details; "
        "the full risk_factor column is included in the processed dataset."
    )
    st.dataframe(
        risk_factor_details[:20],
        width="stretch",
        hide_index=True
    )

except ValueError as error:
    st.warning(f"Risk-factor feature was not created: {error}")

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
# NUMERICAL DISTRIBUTION VISUALIZATIONS
# ============================================

numeric_columns = []

for column_index in range(len(headers)):
    is_numeric = True
    has_numeric_value = False

    for row in data:
        if is_missing(row[column_index]):
            continue

        try:
            float(row[column_index])
            has_numeric_value = True
        except ValueError:
            is_numeric = False
            break

    if is_numeric and has_numeric_value:
        numeric_columns.append(headers[column_index])

st.divider()
st.header("📈 Numerical Distributions")
st.write(
    "All numerical columns use manually calculated bins and frequencies, "
    "drawn with bar primitives rather than a built-in histogram function. "
    "Dashed and dotted lines mark the mean and median on continuous features. "
    "Outcome comparisons use shared bins and within-outcome frequencies."
)

if numeric_columns:
    distribution_figure = create_distribution_figure(
        headers,
        data,
        numeric_columns,
        category_mappings
    )

    if distribution_figure is not None:
        st.subheader("Distribution of All Numerical Columns")
        st.pyplot(distribution_figure, width="stretch")
        plt.close(distribution_figure)

    comparison_figure = create_outcome_comparison_figure(
        headers,
        data,
        numeric_columns,
        category_mappings
    )

    if comparison_figure is not None:
        st.subheader("Comparisons by Heart Disease Outcome")
        st.pyplot(comparison_figure, width="stretch")
        plt.close(comparison_figure)
    else:
        st.info(
            "Outcome comparisons are unavailable because a HeartDisease "
            "target column or comparable numerical features were not found."
        )
else:
    st.info("No numerical columns are available to visualize.")


# ============================================
# MANUAL BOX PLOTS AND OUTLIER ANALYSIS
# ============================================

st.divider()
st.header("📦 Manual Box Plots and Outliers")
st.write(
    "Quartiles are calculated manually. The lower and upper outlier fences "
    "are Q1 − 1.5×IQR and Q3 + 1.5×IQR. One-hot indicators, binary features, "
    "the HeartDisease target, and nonpositive Cholesterol/MaxHR measurements "
    "are excluded because their box plots are not useful for continuous-value "
    "outlier analysis."
)

outlier_feature_results = analyze_feature_outliers(
    headers,
    data,
    numeric_columns,
    categorical_columns=category_mappings.keys(),
    target_column="HeartDisease"
)

if outlier_feature_results:
    outlier_records = []

    for result in outlier_feature_results:
        outlier_records.extend(result["outliers"])

    feature_count, outlier_count = st.columns(2)

    with feature_count:
        st.metric("Continuous Features Analyzed", len(outlier_feature_results))

    with outlier_count:
        st.metric("Outlier Observations", len(outlier_records))

    boxplot_figure = create_manual_boxplot_figure(
        outlier_feature_results
    )

    if boxplot_figure is not None:
        st.pyplot(boxplot_figure, width="stretch")
        plt.close(boxplot_figure)

    if outlier_records:
        st.subheader("Records Outside the 1.5×IQR Fences")

        if len(outlier_records) > 100:
            st.caption(
                "Showing the first 100 outlier records; the metric above "
                "counts all detected outliers."
            )

        st.dataframe(
            outlier_records[:100],
            width="stretch",
            hide_index=True
        )
    else:
        st.info("No observations fell outside the 1.5×IQR fences.")
else:
    st.info("No continuous numerical features were available for box plots.")


# ============================================
# ROBUST FEATURE SCALING
# ============================================

st.divider()
st.header("⚖️ Robust Numerical Feature Scaling")
st.write(
    "Features are centered on their median and divided by their "
    "interquartile range (IQR = Q3 − Q1). This robust scaling is less "
    "sensitive to outliers and skew than mean/standard-deviation scaling. "
    "Encoded categorical columns and HeartDisease are left unchanged; "
    "missing values are preserved."
)

scaled_data, scaling_parameters = robust_scale_features(
    headers,
    data,
    numeric_columns,
    categorical_columns=category_mappings.keys(),
    target_column="HeartDisease"
)

if scaling_parameters:
    scaling_display = []

    for column, parameters in scaling_parameters.items():
        scaling_display.append({
            "Feature": column,
            "Median": round(parameters["median"], 4),
            "Q1": round(parameters["q1"], 4),
            "Q3": round(parameters["q3"], 4),
            "IQR": round(parameters["iqr"], 4),
            "Applied Scale": round(parameters["applied_scale"], 4)
        })

    st.subheader("Manual Scaling Parameters")
    st.dataframe(
        scaling_display,
        width="stretch",
        hide_index=True
    )

    if any(parameters["iqr"] == 0 for parameters in scaling_parameters.values()):
        st.info(
            "A feature with zero IQR uses a scale of 1 to avoid division by "
            "zero while preserving its distance from the median."
        )

    scaled_display_data = []

    for row in scaled_data:
        row_dictionary = {}

        for index, column in enumerate(headers):
            row_dictionary[column] = row[index]

        scaled_display_data.append(row_dictionary)

    st.subheader("Dataset with Robust-Scaled Numerical Features")
    st.dataframe(
        scaled_display_data,
        width="stretch",
        hide_index=True
    )
else:
    st.info("No eligible numerical features were found to scale.")

st.subheader("💾 Save Processed Data")
st.caption(
    "Writes the one-hot encoded dataset, engineered risk_factor, and "
    "robust-scaled numerical features to processed_heart.csv. "
    "The HeartDisease target remains unchanged. Saving again replaces this "
    "generated output file."
)

processed_csv_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "processed_heart.csv"
)

if st.button("Save processed data to CSV"):
    try:
        saved_rows = write_csv_file(
            processed_csv_path,
            headers,
            scaled_data
        )
    except OSError as error:
        st.error(f"Could not write processed_heart.csv: {error}")
    else:
        st.success(
            f"Saved {saved_rows} processed records to {processed_csv_path}"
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

        if is_missing(row[selected_index]):
            continue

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

    if is_missing(row[sort_index]):
        continue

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

            raw_value1 = sorted_data[j][sort_index]
            raw_value2 = sorted_data[j + 1][sort_index]
            value1_missing = is_missing(raw_value1)
            value2_missing = is_missing(raw_value2)


            should_swap = False


            if value1_missing and not value2_missing:

                should_swap = True

            elif not value1_missing and not value2_missing:

                value1 = float(raw_value1)
                value2 = float(raw_value2)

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

            value1 = str(
                sorted_data[j][sort_index]
            ).lower()

            value2 = str(
                sorted_data[j + 1][sort_index]
            ).lower()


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
    width="stretch",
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