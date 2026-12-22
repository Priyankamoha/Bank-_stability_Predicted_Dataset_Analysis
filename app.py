import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bank Stability Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>
    .stApp {
        background-color: #f5f7fb;
    }

    [data-testid="stSidebar"] {
        background-color: #10243a;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #10243a;
        margin-bottom: 4px;
    }

    .subtitle {
        color: #667085;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #10243a;
        font-size: 23px;
        font-weight: 700;
    }

    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5eaf1;
    }

    div.stButton > button {
        background-color: #1264a3;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #0b4778;
        color: white;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #1264a3;
        color: white;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Bank_Models"

TARGET_COLUMN = "Went_Defunct"

MODEL_FILES = {
    "Random Forest": "RandomForest_Model.pkl",
    "Logistic Regression": "LogisticRegression_Model.pkl",
    "Decision Tree": "DecisionTree_Model.pkl",
    "Gradient Boosting": "GradientBoosting_Model.pkl",
    "XGBoost": "XGBoost_Model.pkl"
}

# The target was encoded using LabelEncoder:
# No = 0, Yes = 1
TARGET_LABELS = {
    0: "Stable (No)",
    1: "Defunct (Yes)"
}


# ============================================================
# 4. LOAD SAVED MODELS
# ============================================================

@st.cache_resource
def load_model(model_path, file_modified):
    return joblib.load(model_path)


def get_available_models():
    available = {}

    for model_name, filename in MODEL_FILES.items():
        model_path = MODEL_DIR / filename

        if model_path.exists():
            available[model_name] = model_path

    return available


def get_model_features(model):
    """
    Retrieve the original feature columns from the
    saved preprocessing pipeline.
    """

    try:
        preprocessor = model.named_steps["preprocessor"]
        return list(preprocessor.feature_names_in_)

    except Exception:
        return [
            "Bank_Name",
            "Year",
            "Quarter",
            "Capital_Adequacy_Ratio",
            "Non_Performing_Loans_Ratio",
            "Liquidity_Coverage_Ratio",
            "Return_on_Assets",
            "Loan_to_Deposit_Ratio",
            "Net_Interest_Margin",
            "Operational_Efficiency_Ratio"
        ]


def get_feature_types(model):
    """Identify numerical and categorical columns."""

    try:
        preprocessor = model.named_steps["preprocessor"]

        numerical_columns = []
        categorical_columns = []

        for name, transformer, columns in preprocessor.transformers_:

            if name == "num":
                numerical_columns = list(columns)

            elif name == "cat":
                categorical_columns = list(columns)

        return numerical_columns, categorical_columns

    except Exception:
        return [], []


# ============================================================
# 5. DATASET LOADING
# ============================================================

@st.cache_data
def load_dataset(file):
    return pd.read_csv(file)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def prediction_label(value):
    try:
        return TARGET_LABELS[int(value)]
    except (ValueError, TypeError, KeyError):
        return str(value)


def display_prediction(model, input_df):

    prediction = model.predict(input_df)[0]
    label = prediction_label(prediction)

    st.markdown("---")
    st.subheader("Prediction Result")

    if int(prediction) == 1:
        st.error("⚠️ The bank is predicted to be potentially DEFUNCT.")
    else:
        st.success("✅ The bank is predicted to be STABLE.")

    st.metric("Predicted Classification", label)

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_df)[0]

        probability_df = pd.DataFrame({
            "Bank Status": [
                prediction_label(model.classes_[i])
                for i in range(len(model.classes_))
            ],
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Confidence")

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These are model probability estimates, not guaranteed "
            "real-world probabilities of bank failure."
        )


def prepare_batch_data(data, feature_columns):

    missing_columns = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Keep only the features used during training,
    # in exactly the same order.
    return data[feature_columns].copy()


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("# 🏦 BANK INTELLIGENCE")
st.sidebar.caption("Bank Stability Prediction System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Home",
        "📊 Dashboard",
        "🔍 Explore Dataset",
        "🤖 Predict Stability",
        "📁 Batch Prediction",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Powered")
st.sidebar.caption("Bank Stability Analytics")


# ============================================================
# 8. HOME PAGE
# ============================================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">Bank Stability Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'An intelligent platform for analysing financial health '
        'and predicting bank stability.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Welcome to the Bank Stability Prediction System. "
        "Explore financial indicators, analyse bank performance "
        "and generate machine-learning predictions."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Financial Analysis")
        st.write(
            "Explore financial indicators such as capital adequacy, "
            "liquidity, profitability and non-performing loans."
        )

        st.markdown("### 🤖 Machine Learning")
        st.write(
            "Use five trained machine-learning models to "
            "classify bank stability."
        )

    with col2:
        st.markdown("### 🔍 Risk Assessment")
        st.write(
            "Evaluate financial indicators to identify "
            "potential signs of financial instability."
        )

        st.markdown("### 📁 Batch Predictions")
        st.write(
            "Upload multiple bank records and generate "
            "predictions in one operation."
        )

    st.markdown("---")
    st.subheader("Available Machine Learning Models")

    available_models = get_available_models()

    if available_models:
        st.success(
            f"{len(available_models)} trained model(s) found."
        )

        st.write(", ".join(available_models.keys()))

    else:
        st.warning(
            "No saved model files were found. "
            "Place your trained .pkl files in the same folder as app.py."
        )


# ============================================================
# 9. DASHBOARD PAGE
# ============================================================

elif page == "📊 Dashboard":

    st.markdown(
        '<div class="main-title">Bank Performance Dashboard</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload Bank Stability Dataset",
        type=["csv"],
        key="dashboard_upload"
    )

    if uploaded_file is not None:

        data = load_dataset(uploaded_file)

        total_records = len(data)
        total_columns = len(data.columns)
        missing_values = int(data.isnull().sum().sum())

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", f"{total_records:,}")
        col2.metric("Total Features", total_columns)
        col3.metric("Missing Values", missing_values)

        st.markdown("---")
        st.subheader("Dataset Preview")
        st.dataframe(data.head(10), use_container_width=True)

        if TARGET_COLUMN in data.columns:

            st.subheader("Bank Stability Distribution")

            target_counts = data[TARGET_COLUMN].value_counts()

            st.bar_chart(target_counts)

            st.subheader("Target Distribution")

            st.write(
                (target_counts / target_counts.sum() * 100)
                .round(2)
                .rename("Percentage")
            )

        else:
            st.warning(
                f"The dataset does not contain {TARGET_COLUMN}."
            )

    else:
        st.info("Upload your CSV dataset to view the dashboard.")


# ============================================================
# 10. EXPLORE DATASET PAGE
# ============================================================

elif page == "🔍 Explore Dataset":

    st.markdown(
        '<div class="main-title">Explore Your Dataset</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"],
        key="explore_upload"
    )

    if uploaded_file is not None:

        data = load_dataset(uploaded_file)

        tab1, tab2, tab3, tab4 = st.tabs([
            "Data Preview",
            "Statistics",
            "Missing Values",
            "Correlation"
        ])

        with tab1:
            st.subheader("First 10 Records")
            st.dataframe(data.head(10), use_container_width=True)

            st.subheader("Dataset Information")
            info_df = pd.DataFrame({
                "Column": data.columns,
                "Data Type": data.dtypes.astype(str).values,
                "Non-Null Count": data.notnull().sum().values
            })

            st.dataframe(info_df, use_container_width=True)

        with tab2:
            st.subheader("Descriptive Statistics")
            st.dataframe(
                data.describe(include="all").T,
                use_container_width=True
            )

        with tab3:
            missing_df = pd.DataFrame({
                "Missing Values": data.isnull().sum(),
                "Missing Percentage": (
                    data.isnull().mean() * 100
                ).round(2)
            })

            st.dataframe(missing_df, use_container_width=True)

            st.bar_chart(data.isnull().sum())

        with tab4:

            numeric_data = data.select_dtypes(include=np.number)

            if numeric_data.shape[1] >= 2:

                fig, ax = plt.subplots(figsize=(12, 7))

                sns.heatmap(
                    numeric_data.corr(),
                    annot=True,
                    cmap="coolwarm",
                    fmt=".2f",
                    ax=ax
                )

                ax.set_title("Financial Feature Correlation")

                st.pyplot(fig)
                plt.close(fig)

            else:
                st.warning(
                    "At least two numerical columns are required."
                )

    else:
        st.info("Upload a dataset to explore its contents.")


# ============================================================
# 11. INDIVIDUAL PREDICTION PAGE
# ============================================================

elif page == "🤖 Predict Stability":

    st.markdown(
        '<div class="main-title">Bank Stability Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter the bank financial indicators to generate a prediction.'
        '</div>',
        unsafe_allow_html=True
    )

    available_models = get_available_models()

    if not available_models:

        st.error(
            "No trained models found. "
            "Place the five .pkl model files beside app.py."
        )

    else:

        selected_model_name = st.selectbox(
            "Select Machine Learning Model",
            list(available_models.keys())
        )

        model_path = available_models[selected_model_name]

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime
        )

        feature_columns = get_model_features(model)

        numerical_columns, categorical_columns = (
            get_feature_types(model)
        )

        st.markdown("---")
        st.subheader("Enter Bank Details")

        input_data = {}

        with st.form("bank_prediction_form"):

            col1, col2 = st.columns(2)

            for index, feature in enumerate(feature_columns):

                target_col = col1 if index % 2 == 0 else col2

                with target_col:

                    if feature in categorical_columns:

                        input_data[feature] = st.text_input(
                            feature.replace("_", " "),
                            value=""
                        )

                    elif feature in numerical_columns:

                        input_data[feature] = st.number_input(
                            feature.replace("_", " "),
                            value=0.0,
                            format="%.4f"
                        )

                    else:

                        input_data[feature] = st.text_input(
                            feature.replace("_", " "),
                            value=""
                        )

            submitted = st.form_submit_button(
                "🔍 Predict Bank Stability",
                use_container_width=True
            )

        if submitted:

            try:

                input_df = pd.DataFrame(
                    [input_data],
                    columns=feature_columns
                )

                # Ensure numerical fields remain numerical.
                for feature in numerical_columns:
                    input_df[feature] = pd.to_numeric(
                        input_df[feature],
                        errors="coerce"
                    )

                if input_df.isnull().any().any():
                    st.error(
                        "Please provide valid values for all required fields."
                    )

                else:
                    display_prediction(model, input_df)

                    st.subheader("Submitted Bank Information")
                    st.dataframe(
                        input_df,
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Prediction error: {error}")


# ============================================================
# 12. BATCH PREDICTION PAGE
# ============================================================

elif page == "📁 Batch Prediction":

    st.markdown(
        '<div class="main-title">Batch Bank Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a CSV containing bank financial indicators "
        "to predict multiple records at once."
    )

    available_models = get_available_models()

    if not available_models:

        st.error(
            "No trained model files found beside app.py."
        )

    else:

        selected_model_name = st.selectbox(
            "Choose Model",
            list(available_models.keys()),
            key="batch_model"
        )

        model_path = available_models[selected_model_name]

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime
        )

        feature_columns = get_model_features(model)

        uploaded_file = st.file_uploader(
            "Upload CSV for Batch Prediction",
            type=["csv"],
            key="batch_upload"
        )

        if uploaded_file is not None:

            try:

                batch_data = load_dataset(uploaded_file)

                st.subheader("Uploaded Dataset")
                st.dataframe(
                    batch_data.head(),
                    use_container_width=True
                )

                input_data = prepare_batch_data(
                    batch_data,
                    feature_columns
                )

                if st.button(
                    "🚀 Generate Batch Predictions",
                    use_container_width=True
                ):

                    predictions = model.predict(input_data)

                    results = batch_data.copy()

                    results["Predicted_Status"] = [
                        prediction_label(value)
                        for value in predictions
                    ]

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(input_data)

                        class_labels = [
                            int(value) for value in model.classes_
                        ]

                        if 1 in class_labels:
                            yes_index = class_labels.index(1)

                            results["Defunct_Probability_Percent"] = (
                                probabilities[:, yes_index] * 100
                            ).round(2)

                    st.success(
                        "Batch predictions generated successfully!"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.subheader("Prediction Summary")

                    st.bar_chart(
                        results["Predicted_Status"].value_counts()
                    )

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction Results",
                        data=csv,
                        file_name="Bank_Stability_Predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Batch prediction error: {error}")


# ============================================================
# 13. ABOUT PROJECT PAGE
# ============================================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    ### 🏦 Bank Stability Prediction System

    This project uses machine learning to analyse financial
    indicators and classify bank stability.

    ### Project Objectives

    - Analyse important banking financial indicators.
    - Identify patterns associated with financial instability.
    - Train and compare machine-learning classification models.
    - Generate individual and batch predictions.

    ### Financial Indicators

    - Capital Adequacy Ratio
    - Non-Performing Loans Ratio
    - Liquidity Coverage Ratio
    - Return on Assets
    - Loan to Deposit Ratio
    - Net Interest Margin
    - Operational Efficiency Ratio

    ### Machine Learning Algorithms

    1. Random Forest
    2. Logistic Regression
    3. Decision Tree
    4. Gradient Boosting
    5. XGBoost

    ### Technologies Used

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Matplotlib and Seaborn

    ### Developer

    **Priyanka Mohapatra**
    
    Data Science and Machine Learning Project
    """)

    st.markdown("---")

    st.caption(
        "This application is an analytical project and is not "
        "a substitute for professional banking risk assessment."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#667085;">
        Bank Stability Intelligence |
        Machine Learning Powered Analytics
    </div>
    """,
    unsafe_allow_html=True
)
