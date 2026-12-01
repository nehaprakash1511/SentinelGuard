# ============================================================
# SENTINELGUARD - AI BANKING FRAUD DETECTION DASHBOARD
# Complete integrated Streamlit application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json


from pathlib import Path
from io import BytesIO
from datetime import datetime


# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="SentinelGuard | AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ------------------------------------------------------------
# 2. CUSTOM DESIGN AND STYLING
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Sora:wght@400;500;600;700;800&display=swap');

    :root {
        --background: #090B0A;
        --card: #171A18;
        --card-hover: #1D211E;
        --copper: #C87955;
        --champagne: #E7D8C5;
        --ash: #A8AAA3;
        --border: #303631;
        --jade: #9BAE9D;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--champagne);
    }

    [data-testid="stAppViewContainer"] {
        background: var(--background);
    }

    [data-testid="stHeader"] {
        background: rgba(9, 11, 10, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #101310;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--champagne);
    }

    h1, h2, h3, h4 {
        font-family: 'Sora', sans-serif !important;
        color: var(--champagne) !important;
        letter-spacing: -0.5px;
    }

    p, label, span, li {
        color: var(--ash);
    }

    [data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 20px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--ash) !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--champagne) !important;
        font-family: 'Sora', sans-serif;
    }

    [data-testid="stMetricDelta"] {
        color: var(--jade) !important;
    }

    div[data-testid="stVerticalBlock"] > div:has(> div.stButton) button {
        border-radius: 9px;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: var(--copper);
        color: #090B0A !important;
        border: 1px solid var(--copper);
        border-radius: 9px;
        font-weight: 800;
        min-height: 42px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #D58A66;
        border-color: #D58A66;
        color: #090B0A !important;
    }

    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea,
    [data-baseweb="select"] > div {
        background: #171A18 !important;
        color: var(--champagne) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background: #171A18 !important;
        color: var(--champagne) !important;
    }

    [data-testid="stFileUploader"] {
        background: #171A18;
        border: 1px dashed var(--copper);
        border-radius: 12px;
        padding: 12px;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        background: #171A18;
        border: 1px solid var(--border);
        border-radius: 10px;
    }

    hr {
        border-color: var(--border);
    }

    .brand-title {
        font-family: 'Sora', sans-serif;
        color: var(--champagne);
        font-size: 25px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .brand-subtitle {
        color: var(--ash);
        font-size: 11px;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 3px;
    }

    .page-eyebrow {
        color: var(--copper);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .page-description {
        color: var(--ash);
        font-size: 14px;
        margin-top: -8px;
        margin-bottom: 24px;
    }

    .custom-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
    }

    .custom-card-title {
        color: var(--champagne);
        font-family: 'Sora', sans-serif;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .custom-card-text {
        color: var(--ash);
        font-size: 13px;
        line-height: 1.7;
    }

    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        background: var(--jade);
        border-radius: 50%;
        margin-right: 7px;
    }

    .copper-text {
        color: var(--copper);
    }

    .footer {
        color: #777D76;
        text-align: center;
        font-size: 11px;
        padding: 28px 0 12px 0;
        border-top: 1px solid var(--border);
        margin-top: 35px;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# 3. SESSION STATE
# ------------------------------------------------------------

if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None

if "upload_error" not in st.session_state:
    st.session_state.upload_error = None


# ------------------------------------------------------------
# 4. HELPER FUNCTIONS
# ------------------------------------------------------------

def page_header(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <h1 style="font-size:32px; margin-bottom:14px;">{title}</h1>
        <div class="page-description">{description}</div>
        """,
        unsafe_allow_html=True
    )


def show_card(title, description):
    st.markdown(
        f"""
        <div class="custom-card">
            <div class="custom-card-title">{title}</div>
            <div class="custom-card-text">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def format_number(value):
    try:
        return f"{int(value):,}"
    except (ValueError, TypeError, OverflowError):
        return str(value)


def find_fraud_column(dataframe):
    """
    Looks for common fraud-label column names.
    Does not assume that an arbitrary column is a fraud label.
    """
    possible_names = [
        "is_fraud",
        "fraud",
        "fraudulent",
        "fraud_flag",
        "class",
        "label",
        "target",
        "isfraud",
        "fraud_label"
    ]

    column_lookup = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in dataframe.columns
    }

    for name in possible_names:
        if name in column_lookup:
            return column_lookup[name]

    return None


def convert_fraud_labels(series):
    """
    Converts common fraud labels into True / False.
    Returns None for values that cannot be interpreted safely.
    """
    positive_values = {
        "1", "true", "yes", "y", "fraud",
        "fraudulent", "positive"
    }

    negative_values = {
        "0", "false", "no", "n", "legitimate",
        "genuine", "normal", "non-fraud", "nonfraud",
        "negative"
    }

    def convert_value(value):
        if pd.isna(value):
            return None

        text_value = str(value).strip().lower()

        if text_value in positive_values:
            return True

        if text_value in negative_values:
            return False

        return None

    return series.apply(convert_value)


def get_numeric_columns(dataframe):
    return dataframe.select_dtypes(include=np.number).columns.tolist()


def create_dark_chart():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor("#171A18")
    ax.set_facecolor("#171A18")

    ax.tick_params(colors="#A8AAA3")
    ax.xaxis.label.set_color("#A8AAA3")
    ax.yaxis.label.set_color("#A8AAA3")
    ax.title.set_color("#E7D8C5")

    for spine in ax.spines.values():
        spine.set_color("#303631")

    return fig, ax


def get_dataset():
    return st.session_state.uploaded_data


# ------------------------------------------------------------
# 5. SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <div style="font-size:30px;">🛡️</div>
            <div class="brand-title">SentinelGuard</div>
            <div class="brand-subtitle">Intelligent Fraud Security</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        "<div class='page-eyebrow'>Workspace</div>",
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Transaction Analysis",
            "Fraud Detection",
            "Analytics",
            "AI Model Insights",
            "AI Fraud Prediction",
            "Reports",
            "Settings",
        ],
        label_visibility="collapsed",
        key="page_navigation"
    )

    st.markdown("---")

    st.markdown(
        "<div class='page-eyebrow'>Dataset</div>",
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Upload a CSV file containing transaction records."
    )

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()

            if (
                st.session_state.uploaded_filename != uploaded_file.name
                or st.session_state.uploaded_data is None
            ):
                try:
                    dataframe = pd.read_csv(BytesIO(file_bytes))
                except UnicodeDecodeError:
                    dataframe = pd.read_csv(
                        BytesIO(file_bytes),
                        encoding="latin-1"
                    )

                if dataframe.empty:
                    raise ValueError("The uploaded CSV file contains no records.")

                st.session_state.uploaded_data = dataframe
                st.session_state.uploaded_filename = uploaded_file.name
                st.session_state.upload_error = None

        except Exception as error:
            st.session_state.uploaded_data = None
            st.session_state.uploaded_filename = None
            st.session_state.upload_error = str(error)

    if st.session_state.upload_error:
        st.error(
            "Unable to read the CSV file: "
            + st.session_state.upload_error
        )

    if get_dataset() is not None:
        st.markdown(
            f"""
            <div class="custom-card">
                <div class="custom-card-title">Dataset connected</div>
                <div class="custom-card-text">
                    <span class="status-dot"></span>
                    {st.session_state.uploaded_filename}
                    <br><br>
                    {format_number(len(get_dataset()))} records loaded
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.caption("No transaction dataset uploaded.")

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:11px; color:#777D76; line-height:1.8;">
            SENTINELGUARD V1.0<br>
            AI BANKING SECURITY PLATFORM<br>
            <span style="color:#C87955;">●</span> Dashboard interface
        </div>
        """,
        unsafe_allow_html=True
    )


# ------------------------------------------------------------
# 6. SHARED DATA INFORMATION
# ------------------------------------------------------------

df = get_dataset()

fraud_column = find_fraud_column(df) if df is not None else None

fraud_labels = (
    convert_fraud_labels(df[fraud_column])
    if df is not None and fraud_column is not None
    else None
)

fraud_labels_valid = (
    fraud_labels.dropna()
    if fraud_labels is not None
    else pd.Series(dtype=bool)
)

fraud_count = (
    int(fraud_labels_valid.sum())
    if not fraud_labels_valid.empty
    else None
)

legitimate_count = (
    int((fraud_labels_valid == False).sum())
    if not fraud_labels_valid.empty
    else None
)


# ------------------------------------------------------------
# 7. OVERVIEW PAGE
# ------------------------------------------------------------

if selected_page == "Overview":

    page_header(
        "Command Centre",
        "Security Overview",
        "A central workspace for exploring banking transactions and fraud-related data."
    )

    if df is None:

        st.markdown(
            """
            <div class="custom-card">
                <div class="custom-card-title">
                    Welcome to SentinelGuard
                </div>
                <div class="custom-card-text">
                    Your intelligent banking fraud analysis workspace is ready.
                    Upload a transaction dataset using the sidebar to begin
                    exploring transaction records, data quality and fraud labels.
                    <br><br>
                    No transaction statistics are displayed until real data
                    has been uploaded.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            show_card(
                "01 · Transaction Analysis",
                "Inspect uploaded transaction records and their columns."
            )

        with col2:
            show_card(
                "02 · Fraud Exploration",
                "Explore fraud labels when they are available in your dataset."
            )

        with col3:
            show_card(
                "03 · Analytics",
                "Review missing values, distributions and numerical patterns."
            )

        st.info(
            "To begin, upload your banking transaction CSV file in the sidebar."
        )

    else:

        total_records = len(df)
        total_columns = len(df.columns)
        missing_values = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total Transactions",
            format_number(total_records)
        )

        metric2.metric(
            "Total Features",
            format_number(total_columns)
        )

        metric3.metric(
            "Missing Values",
            format_number(missing_values)
        )

        metric4.metric(
            "Duplicate Records",
            format_number(duplicate_rows)
        )

        st.markdown("### Dataset Snapshot")

        left, right = st.columns([1.5, 1])

        with left:
            st.markdown("#### Recent Transaction Records")
            st.dataframe(
                df.head(8),
                use_container_width=True,
                hide_index=True
            )

        with right:
            st.markdown("#### Data Quality")

            quality_data = pd.DataFrame(
                {
                    "Metric": [
                        "Rows",
                        "Columns",
                        "Missing values",
                        "Duplicate rows"
                    ],
                    "Value": [
                        total_records,
                        total_columns,
                        missing_values,
                        duplicate_rows
                    ]
                }
            )

            st.dataframe(
                quality_data,
                use_container_width=True,
                hide_index=True
            )

            if fraud_column is not None and fraud_count is not None:
                st.markdown("#### Fraud Label Summary")

                st.metric(
                    "Rows labelled as fraud",
                    format_number(fraud_count)
                )

                st.metric(
                    "Rows labelled as legitimate",
                    format_number(legitimate_count)
                )
            else:
                st.info(
                    "No recognised fraud-label column was found."
                )

        st.markdown("### Dataset Information")

        info_col1, info_col2 = st.columns(2)

        with info_col1:
            st.write("**File name:**", st.session_state.uploaded_filename)
            st.write("**Rows:**", format_number(len(df)))
            st.write("**Columns:**", format_number(len(df.columns)))

        with info_col2:
            st.write(
                "**Numeric columns:**",
                len(get_numeric_columns(df))
            )
            st.write(
                "**Text/category columns:**",
                len(df.select_dtypes(include=["object", "category"]).columns)
            )
            st.write(
                "**Fraud label column:**",
                str(fraud_column) if fraud_column is not None else "Not detected"
            )


# ------------------------------------------------------------
# 8. TRANSACTION ANALYSIS PAGE
# ------------------------------------------------------------

elif selected_page == "Transaction Analysis":

    page_header(
        "Data Explorer",
        "Transaction Analysis",
        "Explore, inspect and understand the uploaded transaction records."
    )

    if df is None:
        st.warning("Upload a CSV dataset from the sidebar to analyse transactions.")

    else:

        st.markdown("### Transaction Dataset")

        st.caption(
            f"Showing {format_number(len(df))} records and {len(df.columns)} columns."
        )

        search_text = st.text_input(
            "Search transaction records",
            placeholder="Enter a value to search..."
        )

        display_df = df.copy()

        if search_text.strip():
            matching_rows = display_df.astype(str).apply(
                lambda column: column.str.contains(
                    search_text,
                    case=False,
                    na=False,
                    regex=False
                )
            ).any(axis=1)

            display_df = display_df[matching_rows]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"{format_number(len(display_df))} matching records displayed."
        )

        st.markdown("### Column Information")

        column_info = pd.DataFrame(
            {
                "Column": df.columns.astype(str),
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": df.nunique(dropna=True).values
            }
        )

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Dataset Summary")

        st.dataframe(
            df.describe(include="all").transpose(),
            use_container_width=True
        )


# ------------------------------------------------------------
# 9. FRAUD DETECTION PAGE
# ------------------------------------------------------------

elif selected_page == "Fraud Detection":

    page_header(
        "Risk Monitoring",
        "Fraud Detection",
        "Inspect transaction labels and identify fraud records already marked in your dataset."
    )

    if df is None:

        st.warning("Upload a transaction dataset to explore fraud-related records.")

    elif fraud_column is None:

        st.warning(
            "A recognised fraud-label column was not found in this dataset."
        )

        st.markdown(
            """
            <div class="custom-card">
                <div class="custom-card-title">Fraud analysis needs a target label</div>
                <div class="custom-card-text">
                    To count known fraud and legitimate transactions, the dataset
                    must contain a fraud-label column such as
                    <b>is_fraud</b>, <b>fraud</b>, <b>fraud_flag</b> or
                    <b>Class</b>.
                    <br><br>
                    This page will not guess which transactions are fraudulent.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    elif fraud_labels_valid.empty:

        st.warning(
            f"The column '{fraud_column}' was found, but its values could not "
            "be safely interpreted as common fraud labels."
        )

        st.write("Observed label values:")
        st.write(df[fraud_column].value_counts(dropna=False))

    else:

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Fraud-labelled Records",
            format_number(fraud_count)
        )

        metric2.metric(
            "Legitimate-labelled Records",
            format_number(legitimate_count)
        )

        metric3.metric(
            "Rows with Recognised Labels",
            format_number(len(fraud_labels_valid))
        )

        st.markdown("### Fraud Label Distribution")

        label_counts = pd.Series(
            {
                "Fraud": fraud_count,
                "Legitimate": legitimate_count
            }
        )

        fig, ax = create_dark_chart()

        bars = ax.bar(
            label_counts.index,
            label_counts.values,
            color=["#C87955", "#9BAE9D"],
            width=0.5
        )

        ax.set_ylabel("Number of records")
        ax.set_title("Fraud and Legitimate Label Counts", pad=15)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                format_number(height),
                ha="center",
                va="bottom",
                color="#E7D8C5"
            )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("### Filter Transaction Labels")

        label_filter = st.selectbox(
            "Choose records to display",
            ["All recognised labels", "Fraud-labelled only", "Legitimate-labelled only"]
        )

        fraud_rows = df.loc[fraud_labels == True]
        legitimate_rows = df.loc[fraud_labels == False]

        if label_filter == "Fraud-labelled only":
            result_df = fraud_rows

        elif label_filter == "Legitimate-labelled only":
            result_df = legitimate_rows

        else:
            result_df = df.loc[fraud_labels.notna()]

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These are existing labels in your uploaded dataset, not predictions "
            "from a trained AI model."
        )


# ------------------------------------------------------------
# 10. ANALYTICS PAGE
# ------------------------------------------------------------

elif selected_page == "Analytics":

    page_header(
        "Data Intelligence",
        "Analytics & Insights",
        "Explore numerical distributions, missing data and relationships between features."
    )

    if df is None:

        st.warning("Upload a CSV dataset to view analytics.")

    else:

        numeric_columns = get_numeric_columns(df)

        st.markdown("### Data Quality Analysis")

        missing_data = df.isna().sum().sort_values(ascending=False)

        missing_data = missing_data[missing_data > 0]

        if missing_data.empty:

            st.success("No missing values were found in the uploaded dataset.")

        else:

            missing_df = missing_data.reset_index()
            missing_df.columns = ["Column", "Missing Values"]

            st.dataframe(
                missing_df,
                use_container_width=True,
                hide_index=True
            )

            fig, ax = create_dark_chart()

            ax.barh(
                missing_data.index.astype(str),
                missing_data.values,
                color="#C87955"
            )

            ax.set_xlabel("Missing values")
            ax.set_title("Missing Values by Column", pad=15)
            ax.invert_yaxis()

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("### Numerical Feature Analysis")

        if not numeric_columns:

            st.info("No numerical columns are available in this dataset.")

        else:

            selected_column = st.selectbox(
                "Select a numerical feature",
                numeric_columns
            )

            selected_values = pd.to_numeric(
                df[selected_column],
                errors="coerce"
            ).dropna()

            if selected_values.empty:

                st.info("This feature does not contain usable numerical values.")

            else:

                stat1, stat2, stat3, stat4 = st.columns(4)

                stat1.metric(
                    "Mean",
                    f"{selected_values.mean():,.3f}"
                )

                stat2.metric(
                    "Median",
                    f"{selected_values.median():,.3f}"
                )

                stat3.metric(
                    "Minimum",
                    f"{selected_values.min():,.3f}"
                )

                stat4.metric(
                    "Maximum",
                    f"{selected_values.max():,.3f}"
                )

                fig, ax = create_dark_chart()

                ax.hist(
                    selected_values,
                    bins=30,
                    color="#C87955",
                    edgecolor="#090B0A"
                )

                ax.set_xlabel(selected_column)
                ax.set_ylabel("Frequency")
                ax.set_title(
                    f"Distribution of {selected_column}",
                    pad=15
                )

                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.markdown("### Feature Correlation")

        if len(numeric_columns) >= 2:

            correlation = df[numeric_columns].corr(numeric_only=True)

            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor("#171A18")
            ax.set_facecolor("#171A18")

            sns.heatmap(
                correlation,
                cmap="YlOrBr",
                annot=False,
                linewidths=0.4,
                linecolor="#303631",
                ax=ax
            )

            ax.set_title(
                "Numerical Feature Correlation",
                color="#E7D8C5",
                pad=15
            )

            ax.tick_params(colors="#A8AAA3")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        else:

            st.info(
                "At least two numerical columns are required for correlation analysis."
            )


# ------------------------------------------------------------
# 11. AI MODEL INSIGHTS PAGE
# ------------------------------------------------------------

elif selected_page == "AI Model Insights":

    import json
    from pathlib import Path

    page_header(
        "Machine Intelligence",
        "AI Model Insights",
        "Live performance insights from your trained SentinelGuard fraud detection model."
    )

    # Load saved model metadata
    metadata_path = Path(__file__).resolve().parent / "model_metadata.json"

    if metadata_path.exists():

        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

            metrics = metadata["metrics"]

            st.success(
                "Random Forest model trained and evaluated successfully."
            )

            st.markdown("### Model Overview")

            info_col1, info_col2, info_col3 = st.columns(3)

            with info_col1:
                st.metric("AI Algorithm", metadata["model_name"])

            with info_col2:
                st.metric(
                    "Total Transactions",
                    f'{metadata["total_transactions"]:,}'
                )

            with info_col3:
                st.metric(
                    "Input Features",
                    len(metadata["features"])
                )

            st.markdown("### Model Performance")

            metric_col1, metric_col2, metric_col3 = st.columns(3)

            with metric_col1:
                st.metric(
                    "Accuracy",
                    f'{metrics["Accuracy"] * 100:.2f}%'
                )

            with metric_col2:
                st.metric(
                    "Precision",
                    f'{metrics["Precision"] * 100:.2f}%'
                )

            with metric_col3:
                st.metric(
                    "Recall",
                    f'{metrics["Recall"] * 100:.2f}%'
                )

            metric_col4, metric_col5 = st.columns(2)

            with metric_col4:
                st.metric(
                    "F1-Score",
                    f'{metrics["F1-score"] * 100:.2f}%'
                )

            with metric_col5:
                st.metric(
                    "ROC-AUC",
                    f'{metrics["ROC-AUC"] * 100:.2f}%'
                )

            st.markdown("### Training & Testing Details")

            data_col1, data_col2 = st.columns(2)

            with data_col1:
                st.metric(
                    "Training Transactions",
                    f'{metadata["training_transactions"]:,}'
                )

            with data_col2:
                st.metric(
                    "Testing Transactions",
                    f'{metadata["testing_transactions"]:,}'
                )

            st.markdown("### Confusion Matrix")

            confusion_matrix = pd.DataFrame(
                metrics["Confusion Matrix"],
                index=["Actual Normal", "Actual Fraud"],
                columns=["Predicted Normal", "Predicted Fraud"]
            )

            st.dataframe(
                confusion_matrix,
                use_container_width=True
            )

            st.caption(
                "Rows represent actual transaction classes. "
                "Columns represent predicted transaction classes."
            )

            st.markdown("### Model Input Features")

            with st.expander("View all 30 model features"):
                st.write(metadata["features"])

            st.markdown("### Model Information")

            st.write("**Algorithm:**", metadata["model_name"])
            st.write("**Model file:**", metadata["model_file"])
            st.write("**Training dataset:**", metadata["dataset"])

            st.info(
                "These are the saved evaluation results from the original "
                "credit card dataset. They are not live predictions."
            )

            st.warning(
                "This model requires all 30 original input features. "
                "The current 4-column test_transactions.csv file is not "
                "compatible with this model for fraud prediction."
            )

        except (KeyError, ValueError, OSError, TypeError) as error:
            st.error(f"Unable to read model information: {error}")

    else:
        st.error(
            "Model metadata file not found. Please check model_metadata.json."
        )


# ------------------------------------------------------------
# 12. AI FRAUD PREDICTION PAGE
# ------------------------------------------------------------

elif selected_page == "AI Fraud Prediction":

    page_header(
        "Live Risk Assessment",
        "AI Fraud Prediction",
        "Upload transaction records in the original model format to receive "
        "Random Forest fraud-risk predictions."
    )

    model_dir = Path(__file__).resolve().parent
    model_path = model_dir / "random_forest_model.joblib"
    metadata_path = model_dir / "model_metadata.json"

    st.markdown("### Before you upload")

    st.info(
        "This model was trained on the credit-card dataset. Your CSV must contain "
        "the same 30 input features used during training: Time, V1 to V28, and Amount. "
        "A simple file containing transaction_id, amount, transaction_type and "
        "is_fraud is NOT compatible with this model."
    )

    if not model_path.exists():
        st.error(
            "The trained model file was not found. Make sure "
            "'random_forest_model.joblib' is in the same folder as app.py."
        )
    elif not metadata_path.exists():
        st.error(
            "The model metadata file was not found. Make sure "
            "'model_metadata.json' is in the same folder as app.py."
        )
    else:
        try:
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                model_metadata = json.load(metadata_file)

            required_features = model_metadata.get("features", [])

            if not required_features:
                st.error("The metadata file does not contain the model feature list.")
            else:
                st.markdown("### Required model inputs")
                with st.expander("View the 30 required feature names"):
                    st.code(", ".join(required_features), language="text")

                prediction_file = st.file_uploader(
                    "Upload a compatible transaction CSV",
                    type=["csv"],
                    key="ai_prediction_csv",
                    help="The file must contain every feature listed above."
                )

                if prediction_file is not None:
                    try:
                        prediction_input = pd.read_csv(prediction_file)

                        missing_features = [
                            feature for feature in required_features
                            if feature not in prediction_input.columns
                        ]

                        if prediction_input.empty:
                            st.error("The uploaded prediction CSV contains no rows.")
                        elif missing_features:
                            st.error(
                                "This CSV is not compatible with the trained model. "
                                "Missing required columns: "
                                + ", ".join(missing_features)
                            )
                        else:
                            # Only the exact training features are sent to the model.
                            model_input = prediction_input[required_features].copy()

                            for feature in required_features:
                                model_input[feature] = pd.to_numeric(
                                    model_input[feature], errors="coerce"
                                )

                            invalid_counts = model_input.isna().sum()
                            invalid_columns = invalid_counts[invalid_counts > 0]

                            if not invalid_columns.empty:
                                details = ", ".join(
                                    f"{column}: {int(count)}"
                                    for column, count in invalid_columns.items()
                                )
                                st.error(
                                    "Some required feature values are missing or "
                                    "not numeric. Please correct these values first. "
                                    + details
                                )
                            elif not np.isfinite(model_input.to_numpy(dtype=float)).all():
                                st.error(
                                    "The CSV contains infinite or invalid numeric values. "
                                    "Please clean the file and upload it again."
                                )
                            else:
                                if st.button(
                                    "Run AI Fraud Analysis",
                                    type="primary",
                                    use_container_width=True
                                ):
                                    with st.spinner("Analysing transactions..."):
                                        trained_model = joblib.load(model_path)

                                        if hasattr(trained_model, "n_features_in_"):
                                            if trained_model.n_features_in_ != len(required_features):
                                                raise ValueError(
                                                    "The model feature count does not "
                                                    "match model_metadata.json."
                                                )

                                        predictions = trained_model.predict(model_input)
                                        result = prediction_input.copy()
                                        result["AI Prediction"] = np.where(
                                            np.asarray(predictions) == 1,
                                            "Fraud",
                                            "Legitimate"
                                        )

                                        if hasattr(trained_model, "predict_proba"):
                                            probabilities = trained_model.predict_proba(
                                                model_input
                                            )
                                            model_classes = list(trained_model.classes_)
                                            if 1 in model_classes:
                                                fraud_index = model_classes.index(1)
                                                result["Fraud Probability (%)"] = (
                                                    probabilities[:, fraud_index] * 100
                                                ).round(2)
                                            else:
                                                result["Fraud Probability (%)"] = np.nan

                                        st.session_state["sentinelguard_prediction_result"] = result

                                saved_result = st.session_state.get(
                                    "sentinelguard_prediction_result"
                                )

                                if saved_result is not None:
                                    st.markdown("### Prediction Results")

                                    fraud_total = int(
                                        (saved_result["AI Prediction"] == "Fraud").sum()
                                    )
                                    legitimate_total = int(
                                        (saved_result["AI Prediction"] == "Legitimate").sum()
                                    )
                                    total_predicted = len(saved_result)

                                    result_col1, result_col2, result_col3 = st.columns(3)
                                    result_col1.metric(
                                        "Transactions Analysed",
                                        format_number(total_predicted)
                                    )
                                    result_col2.metric(
                                        "Predicted Fraud",
                                        format_number(fraud_total)
                                    )
                                    result_col3.metric(
                                        "Predicted Legitimate",
                                        format_number(legitimate_total)
                                    )

                                    st.dataframe(
                                        saved_result,
                                        use_container_width=True,
                                        hide_index=True
                                    )

                                    result_csv = saved_result.to_csv(
                                        index=False
                                    ).encode("utf-8")

                                    st.download_button(
                                        "Download AI Prediction Report",
                                        data=result_csv,
                                        file_name="sentinelguard_ai_predictions.csv",
                                        mime="text/csv",
                                        use_container_width=True
                                    )

                                    st.warning(
                                        "Predictions are model estimates, not proof of "
                                        "fraud. This research model should not be used "
                                        "to approve, reject or block real banking "
                                        "transactions without further validation."
                                    )

                    except (ValueError, TypeError, KeyError, OSError) as error:
                        st.error(f"Unable to analyse this CSV: {error}")
                    except Exception as error:
                        st.error(
                            "An unexpected prediction error occurred: "
                            + str(error)
                        )

        except (OSError, ValueError, KeyError, TypeError) as error:
            st.error(f"Unable to load the model or its metadata: {error}")


# ------------------------------------------------------------
# 13. REPORTS PAGE
# ------------------------------------------------------------


elif selected_page == "Reports":

    page_header(
        "Documentation",
        "Reports & Exports",
        "Generate downloadable summaries from your uploaded transaction dataset."
    )

    if df is None:

        st.warning("Upload a CSV dataset before generating reports.")

    else:

        st.markdown("### Dataset Summary Report")

        summary = pd.DataFrame(
            {
                "Metric": [
                    "File name",
                    "Total records",
                    "Total columns",
                    "Missing values",
                    "Duplicate records",
                    "Numeric columns",
                    "Fraud label column"
                ],
                "Value": [
                    st.session_state.uploaded_filename,
                    len(df),
                    len(df.columns),
                    int(df.isna().sum().sum()),
                    int(df.duplicated().sum()),
                    len(get_numeric_columns(df)),
                    str(fraud_column) if fraud_column is not None else "Not detected"
                ]
            }
        )

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        csv_summary = summary.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Dataset Summary",
            data=csv_summary,
            file_name="sentinelguard_dataset_summary.csv",
            mime="text/csv"
        )

        st.markdown("### Download Transaction Dataset")

        original_csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Uploaded Dataset",
            data=original_csv,
            file_name="sentinelguard_transaction_data.csv",
            mime="text/csv"
        )

        st.markdown("### Download Column Information")

        column_report = pd.DataFrame(
            {
                "Column": df.columns.astype(str),
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": df.nunique(dropna=True).values
            }
        )

        column_csv = column_report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Column Report",
            data=column_csv,
            file_name="sentinelguard_column_report.csv",
            mime="text/csv"
        )


# ------------------------------------------------------------
# 14. SETTINGS PAGE
# ------------------------------------------------------------

elif selected_page == "Settings":

    page_header(
        "System Preferences",
        "Settings",
        "View the current application configuration and dataset status."
    )

    st.markdown("### Application Information")

    settings_data = pd.DataFrame(
        {
            "Setting": [
                "Application",
                "Version",
                "Interface Theme",
                "Primary Accent",
                "Font - Headings",
                "Font - Body",
                "Application Type"
            ],
            "Value": [
                "SentinelGuard",
                "1.0",
                "Obsidian Black",
                "Burnished Copper",
                "Sora",
                "Manrope",
                "Streamlit Web Application"
            ]
        }
    )

    st.dataframe(
        settings_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dataset Settings")

    if df is None:

        st.info("No dataset is currently loaded.")

    else:

        st.write(
            "**Current file:**",
            st.session_state.uploaded_filename
        )

        st.write(
            "**Number of records:**",
            format_number(len(df))
        )

        st.write(
            "**Number of columns:**",
            format_number(len(df.columns))
        )

        if st.button("Clear Uploaded Dataset", use_container_width=True):

            st.session_state.uploaded_data = None
            st.session_state.uploaded_filename = None
            st.session_state.upload_error = None

            st.rerun()

    st.markdown("### About SentinelGuard")

    show_card(
        "SentinelGuard",
        "An AI-based banking fraud detection project designed to explore "
        "transaction data, identify fraud-related patterns and support "
        "fraud risk analysis through machine learning."
    )


# ------------------------------------------------------------
# 15. FOOTER
# ------------------------------------------------------------

st.markdown(
    """
    <div class="footer">
        SENTINELGUARD · INTELLIGENT BANKING SECURITY
        <br>
        Designed for transaction analysis and fraud detection research
    </div>
    """,
    unsafe_allow_html=True
)