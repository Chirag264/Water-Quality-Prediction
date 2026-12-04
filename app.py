"""
Water Quality Prediction & Analysis - Interactive Streamlit Web Application
VOIS AICTE Batch 2 (2026-2027) Major Project
"""

from pathlib import Path
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------
# 1. Page Setup & Blue/White Professional Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="Water Quality Prediction & Analysis",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main {
            background-color: #f4f8fc;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b2e59 0%, #104581 100%);
        }
        [data-testid="stSidebar"] * {
            color: #ffffff;
        }
        .header-banner {
            background: linear-gradient(100deg, #0d47a1 0%, #1976d2 60%, #29b6f6 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 18px rgba(13, 71, 161, 0.18);
        }
        .header-badge {
            display: inline-block;
            background-color: rgba(255, 255, 255, 0.2);
            color: #ffffff;
            padding: 0.2rem 0.7rem;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .header-banner h1 {
            color: #ffffff;
            margin: 0;
            font-size: 1.95rem;
        }
        .header-banner p {
            color: #e3f2fd;
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
        }
        .metric-card {
            background-color: #ffffff;
            border: 1px solid #d6e4f0;
            border-top: 4px solid #1976d2;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 3px 10px rgba(13, 71, 161, 0.06);
            margin-bottom: 0.8rem;
        }
        .metric-title {
            color: #546e7a;
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            color: #0d47a1;
            font-size: 1.55rem;
            font-weight: 700;
        }
        .metric-sub {
            color: #607d8b;
            font-size: 0.78rem;
            margin-top: 0.2rem;
        }
        .info-panel {
            background-color: #ffffff;
            border: 1px solid #dce8f5;
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
            margin-bottom: 1rem;
        }
        .result-potable {
            background-color: #e8f5e9;
            border: 1px solid #a5d6a7;
            border-left: 7px solid #2e7d32;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            color: #1b5e20;
            margin-bottom: 1rem;
        }
        .result-nonpotable {
            background-color: #ffebee;
            border: 1px solid #ef9a9a;
            border-left: 7px solid #c62828;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            color: #b71c1c;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# File paths inside the project folder
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "water_potability.csv"
MODEL_PATH = BASE_DIR / "best_water_quality_model.pkl"

# Expected feature names and display details
EXPECTED_FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

FEATURE_DETAILS = {
    "ph": {"label": "pH Level", "min": 0.0, "max": 14.0, "step": 0.1, "unit": "pH", "desc": "Acidity or alkalinity level (0-14)"},
    "Hardness": {"label": "Hardness", "min": 0.0, "max": 500.0, "step": 1.0, "unit": "mg/L", "desc": "Capacity to precipitate soap (calcium & magnesium)"},
    "Solids": {"label": "Total Dissolved Solids", "min": 0.0, "max": 80000.0, "step": 100.0, "unit": "ppm", "desc": "Total dissolved minerals and salts"},
    "Chloramines": {"label": "Chloramines", "min": 0.0, "max": 20.0, "step": 0.1, "unit": "ppm", "desc": "Disinfectant chloramine concentration"},
    "Sulfate": {"label": "Sulfate", "min": 0.0, "max": 600.0, "step": 1.0, "unit": "mg/L", "desc": "Amount of sulfates dissolved in water"},
    "Conductivity": {"label": "Conductivity", "min": 0.0, "max": 1000.0, "step": 5.0, "unit": "uS/cm", "desc": "Electrical conductivity of water"},
    "Organic_carbon": {"label": "Organic Carbon", "min": 0.0, "max": 40.0, "step": 0.1, "unit": "ppm", "desc": "Total organic carbon concentration"},
    "Trihalomethanes": {"label": "Trihalomethanes", "min": 0.0, "max": 200.0, "step": 0.5, "unit": "ug/L", "desc": "Chemical disinfection byproduct level"},
    "Turbidity": {"label": "Turbidity", "min": 0.0, "max": 15.0, "step": 0.1, "unit": "NTU", "desc": "Light-scattering suspended solids"},
}


# ---------------------------------------------------------
# 2. Safe Loading & Validation Helper Functions
# ---------------------------------------------------------
@st.cache_data
def load_dataset(csv_path):
    """Load water_potability.csv and validate required columns."""
    if not csv_path.exists():
        return None, "Dataset file `water_potability.csv` was not found in the project folder."
    try:
        dataframe = pd.read_csv(csv_path)
    except Exception as err:
        return None, f"Could not read `water_potability.csv`: {err}"

    required_cols = EXPECTED_FEATURES + ["Potability"]
    missing_cols = []
    for col in required_cols:
        if col not in dataframe.columns:
            missing_cols.append(col)

    if missing_cols:
        return None, f"Dataset is missing required column(s): {', '.join(missing_cols)}"

    return dataframe, ""


@st.cache_resource
def load_and_validate_model(pkl_path):
    """Load best_water_quality_model.pkl and check it is valid and compatible."""
    if not pkl_path.exists():
        return None, "Model file `best_water_quality_model.pkl` was not found. Run `Water_Quality_Prediction.ipynb` first."

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            loaded = joblib.load(pkl_path)
    except Exception as err:
        return None, f"Failed to load `best_water_quality_model.pkl`: {err}. Please re-run `Water_Quality_Prediction.ipynb`."

    if isinstance(loaded, dict):
        bundle = loaded
    else:
        bundle = {"model": loaded, "feature_names": EXPECTED_FEATURES}

    trained_model = bundle.get("model")
    if trained_model is None or not callable(getattr(trained_model, "predict", None)):
        return None, "Loaded file does not contain a valid Scikit-learn model with `.predict()`."

    feature_names = bundle.get("feature_names", EXPECTED_FEATURES)
    if list(feature_names) != EXPECTED_FEATURES:
        return None, f"Model feature order {feature_names} does not match expected features {EXPECTED_FEATURES}."

    warn_msg = ""
    if caught_warnings:
        warn_msg = f"Note: {caught_warnings[0].message}"

    return bundle, warn_msg


def show_metric_card(title, value, subtitle=""):
    """Render a clean blue-accent metric card."""
    sub_html = f'<div class="metric-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_median_defaults(dataframe, feature_names):
    """Compute median values dynamically from the CSV dataset."""
    defaults = {}
    for col in feature_names:
        if dataframe is not None and col in dataframe.columns:
            defaults[col] = round(float(dataframe[col].median()), 2)
        else:
            defaults[col] = 0.0
    return defaults


def get_sample_row_from_csv(dataframe, feature_names, target_label):
    """Pick a complete real sample row from the CSV for live demo presets."""
    if dataframe is None:
        return get_median_defaults(None, feature_names)

    subset = dataframe[dataframe["Potability"] == target_label].dropna()
    if subset.empty:
        return get_median_defaults(dataframe, feature_names)

    row = subset.iloc[0]
    sample_values = {}
    for col in feature_names:
        sample_values[col] = round(float(row[col]), 2)
    return sample_values


def apply_input_values(values_dict):
    """Update all nine session_state input fields at once."""
    for col, val in values_dict.items():
        st.session_state["input_" + col] = val


def plot_confusion_matrix_chart(cm_values, title, cmap="Blues"):
    """Draw a clean Confusion Matrix heatmap from a 2x2 list or array."""
    cm_array = np.array(cm_values)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=["Predicted 0 (Non-potable)", "Predicted 1 (Potable)"],
        yticklabels=["Actual 0 (Non-potable)", "Actual 1 (Potable)"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Load dataset and model bundle safely
df, data_error = load_dataset(DATA_PATH)
model_bundle, model_message = load_and_validate_model(MODEL_PATH)

# ---------------------------------------------------------
# 3. Sidebar Navigation & Live Status
# ---------------------------------------------------------
st.sidebar.title("💧 Navigation")
st.sidebar.caption("VOIS AICTE Batch 2 (2026–2027)")

page = st.sidebar.radio(
    "Choose a Section",
    [
        "Home / Dashboard",
        "Water Quality Prediction",
        "Dataset Analysis",
        "Model Performance",
        "About Project",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**System Status**")
if df is not None:
    st.sidebar.success(f"Dataset Ready ({df.shape[0]:,} rows)")
else:
    st.sidebar.error("Dataset Missing / Invalid")

if model_bundle is not None:
    loaded_name = model_bundle.get("best_model_name", "Trained Model")
    st.sidebar.success(f"Model Ready: {loaded_name}")
    if model_message:
        st.sidebar.warning(model_message)
else:
    st.sidebar.warning("Model Missing / Invalid")

# Top Header Banner
st.markdown(
    """
    <div class="header-banner">
        <div class="header-badge">VOIS AICTE Batch 2 (2026–2027) • Major Project</div>
        <h1>💧 Water Quality Prediction & Analysis</h1>
        <p>Interactive Machine Learning Dashboard for Water Potability Screening & Data Exploration</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 4. Page 1: HOME / DASHBOARD
# ---------------------------------------------------------
if page == "Home / Dashboard":
    st.subheader("Interactive Project Dashboard")
    st.write(
        "Welcome! Explore the water quality dataset, compare five Machine Learning models, "
        "and test your own water measurements on the **Water Quality Prediction** page."
    )

    if data_error:
        st.error(data_error)
    if model_bundle is None:
        st.warning(model_message)

    col1, col2, col3, col4 = st.columns(4)

    if df is not None:
        total_rows = int(df.shape[0])
        total_features = int(df.shape[1] - 1)
        non_potable_count = int((df["Potability"] == 0).sum())
        potable_count = int((df["Potability"] == 1).sum())
        potable_pct = round((potable_count / total_rows) * 100, 1)
        missing_total = int(df.isnull().sum().sum())
        duplicate_count = int(df.duplicated().sum())

        with col1:
            show_metric_card("Total Samples", f"{total_rows:,}", f"{duplicate_count} duplicate rows")
        with col2:
            show_metric_card("Input Features", str(total_features), "Chemical & physical properties")
        with col3:
            show_metric_card("Potable Samples", f"{potable_pct}%", f"{potable_count:,} potable vs {non_potable_count:,} non-potable")
    else:
        with col1:
            show_metric_card("Total Samples", "Missing CSV")
        with col2:
            show_metric_card("Input Features", "N/A")
        with col3:
            show_metric_card("Potable Samples", "N/A")

    with col4:
        if model_bundle is not None and "test_metrics" in model_bundle:
            test_f1 = model_bundle["test_metrics"]["F1-Score"]
            best_name = model_bundle.get("best_model_name", "Model")
            show_metric_card("Best Model Test F1", f"{test_f1:.4f}", f"Selected: {best_name}")
        else:
            show_metric_card("Best Model Test F1", "Not Trained", "Run notebook to train")

    left_col, right_col = st.columns([1.15, 1])

    with left_col:
        st.markdown('<div class="info-panel">', unsafe_allow_html=True)
        st.markdown("### What You Can Do Here")
        st.write("1. **Water Quality Prediction:** Enter 9 measurements or load sample presets, see class probabilities, compare against dataset medians, and download your CSV report.")
        st.write("2. **Dataset Analysis:** Filter rows by Potability, inspect missing data, and explore distributions and correlations.")
        st.write("3. **Model Performance:** Compare all 5 ML models, inspect the confusion matrix, review threshold tradeoff experiments, and check feature importance.")
        st.write("4. **About Project:** Review problem statement, live feature reference table, and project limitations.")
        st.markdown("</div>", unsafe_allow_html=True)

        if model_bundle is not None and "test_metrics" in model_bundle:
            metrics = model_bundle["test_metrics"]
            default_t = model_bundle.get("default_threshold", 0.50)
            selected_t = model_bundle.get("selected_threshold", 0.50)
            st.markdown('<div class="info-panel">', unsafe_allow_html=True)
            st.markdown(f"### Saved Model Summary (`{model_bundle.get('best_model_name', 'Model')}`)")
            st.write(
                f"- **Test Metrics (Default Threshold `{default_t:.2f}`):** Accuracy `{metrics['Accuracy']:.4f}` | "
                f"Precision `{metrics['Precision']:.4f}` | Recall `{metrics['Recall']:.4f}` | "
                f"F1-Score `{metrics['F1-Score']:.4f}` | ROC-AUC `{metrics['ROC-AUC']:.4f}`\n"
                f"- **CV-Selected Threshold:** `{selected_t:.2f}` (selected on `X_train` CV to improve potable Recall & F1)\n"
                "- **Preprocessing:** `SimpleImputer(strategy='median')` inside Scikit-learn `Pipeline`\n"
                "- **Imbalance Handling:** `class_weight='balanced'` + F1-Score selection"
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        if df is not None:
            st.markdown('<div class="info-panel">', unsafe_allow_html=True)
            st.markdown("### Dataset Class Balance")
            fig_home, ax_home = plt.subplots(figsize=(5.5, 3.6))
            sns.countplot(
                x="Potability",
                data=df,
                hue="Potability",
                palette=["#e65100", "#2e7d32"],
                legend=False,
                ax=ax_home,
            )
            ax_home.set_xticks([0, 1])
            ax_home.set_xticklabels([f"Non-potable (0)\n{non_potable_count:,}", f"Potable (1)\n{potable_count:,}"])
            ax_home.set_xlabel("")
            ax_home.set_ylabel("Number of Samples")
            ax_home.set_title("Potability Distribution in water_potability.csv")
            plt.tight_layout()
            st.pyplot(fig_home)
            plt.close(fig_home)
            st.caption(f"Total missing values across dataset: {missing_total:,} cells (handled safely inside the pipeline).")
            st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "**Important Note:** Predictions come from statistical patterns in `water_potability.csv` and "
        "serve as educational early screening only — never as proof of real-world drinking water safety."
    )


# ---------------------------------------------------------
# 5. Page 2: WATER QUALITY PREDICTION
# ---------------------------------------------------------
elif page == "Water Quality Prediction":
    st.subheader("Interactive Water Potability Predictor")

    if model_bundle is None:
        st.error(model_message)
        st.stop()

    trained_model = model_bundle["model"]
    feature_order = list(model_bundle.get("feature_names", EXPECTED_FEATURES))
    median_defaults = get_median_defaults(df, feature_order)
    sample_potable = get_sample_row_from_csv(df, feature_order, 1)
    sample_non_potable = get_sample_row_from_csv(df, feature_order, 0)

    # Initialize session state defaults once
    for col in feature_order:
        state_key = "input_" + col
        if state_key not in st.session_state:
            st.session_state[state_key] = median_defaults[col]

    # Quick preset buttons for live demo
    st.markdown("**Quick Fill Presets (for Testing & Live Demo):**")
    preset_col1, preset_col2, preset_col3 = st.columns(3)
    with preset_col1:
        st.button(
            "Load Sample Potable Case",
            on_click=apply_input_values,
            args=(sample_potable,),
            width="stretch",
        )
    with preset_col2:
        st.button(
            "Load Sample Non-potable Case",
            on_click=apply_input_values,
            args=(sample_non_potable,),
            width="stretch",
        )
    with preset_col3:
        st.button(
            "Reset to Dataset Medians",
            on_click=apply_input_values,
            args=(median_defaults,),
            width="stretch",
        )

    st.markdown("---")
    st.write(
        "Adjust the nine water measurements below. You may also clear any box (leave empty) to see "
        "how the pipeline automatically imputes missing values using the training median."
    )

    entered_values = {}
    cols = st.columns(3)
    for index, col in enumerate(feature_order):
        info = FEATURE_DETAILS[col]
        if df is not None and col in df.columns:
            col_min = round(float(df[col].min()), 1)
            col_max = round(float(df[col].max()), 1)
            range_hint = f"CSV median: {median_defaults[col]} {info['unit']} (range {col_min}–{col_max})"
        else:
            range_hint = f"Unit: {info['unit']}"

        with cols[index % 3]:
            entered_values[col] = st.number_input(
                label=f"{info['label']} ({info['unit']})",
                min_value=info["min"],
                max_value=info["max"],
                step=info["step"],
                format="%.2f",
                key="input_" + col,
                help=f"{info['desc']}. {range_hint}",
            )

    default_threshold = float(model_bundle.get("default_threshold", 0.50))
    cv_selected_threshold = float(model_bundle.get("selected_threshold", default_threshold))

    threshold_choice = st.radio(
        "Decision Threshold for Classification",
        [
            f"Default Threshold ({default_threshold:.2f}) — Conservative / Fewer False Positives",
            f"CV-Selected Threshold ({cv_selected_threshold:.2f}) — Higher Potable Recall & F1",
        ],
        horizontal=True,
        help="Thresholds were evaluated strictly on X_train cross-validation, never on the test set.",
    )
    active_threshold = cv_selected_threshold if f"{cv_selected_threshold:.2f}" in threshold_choice else default_threshold

    predict_clicked = st.button("🔍 Predict Water Potability", type="primary", width="stretch")

    if predict_clicked:
        try:
            row_data = {}
            missing_fields = []

            for col in feature_order:
                val = entered_values[col]
                if val is None or pd.isna(val):
                    row_data[col] = np.nan
                    missing_fields.append(col)
                else:
                    num_val = float(val)
                    if not np.isfinite(num_val):
                        raise ValueError(f"Invalid number entered for {col}.")
                    if num_val < FEATURE_DETAILS[col]["min"] or num_val > FEATURE_DETAILS[col]["max"]:
                        raise ValueError(f"{col} must be between {FEATURE_DETAILS[col]['min']} and {FEATURE_DETAILS[col]['max']}.")
                    row_data[col] = num_val

            input_df = pd.DataFrame([row_data], columns=feature_order)

            # Match predict_proba() columns explicitly using trained_model.classes_
            prob_non_potable = None
            prob_potable = None
            if hasattr(trained_model, "predict_proba") and hasattr(trained_model, "classes_"):
                probabilities = trained_model.predict_proba(input_df)[0]
                class_list = list(trained_model.classes_)
                if 0 in class_list and 1 in class_list:
                    prob_non_potable = float(probabilities[class_list.index(0)])
                    prob_potable = float(probabilities[class_list.index(1)])

            if prob_potable is not None:
                prediction = 1 if prob_potable >= active_threshold else 0
            else:
                prediction = int(trained_model.predict(input_df)[0])

            st.markdown("### Prediction Result")
            st.caption(f"Active Decision Threshold: `{active_threshold:.2f}` (Potable if P(1) >= {active_threshold:.2f})")

            if missing_fields:
                st.info(
                    "Empty field(s) (" + ", ".join(missing_fields) + ") were automatically filled "
                    "with the training median inside the pipeline."
                )

            if prediction == 1:
                prob_line = (
                    f"<p><strong>Potable (1) Probability:</strong> {prob_potable * 100:.2f}% &nbsp;|&nbsp; "
                    f"<strong>Non-potable (0) Probability:</strong> {prob_non_potable * 100:.2f}%</p>"
                    if prob_potable is not None else ""
                )
                st.markdown(
                    f"""
                    <div class="result-potable">
                        <h3>Prediction: 1 = Potable</h3>
                        {prob_line}
                        <p>This sample matches the <strong>Potable (1)</strong> pattern learned from the dataset.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prob_line = (
                    f"<p><strong>Non-potable (0) Probability:</strong> {prob_non_potable * 100:.2f}% &nbsp;|&nbsp; "
                    f"<strong>Potable (1) Probability:</strong> {prob_potable * 100:.2f}%</p>"
                    if prob_non_potable is not None else ""
                )
                st.markdown(
                    f"""
                    <div class="result-nonpotable">
                        <h3>Prediction: 0 = Non-potable</h3>
                        {prob_line}
                        <p>This sample matches the <strong>Non-potable (0)</strong> pattern learned from the dataset.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Safety disclaimer directly next to prediction result
            st.warning(
                "**Safety Disclaimer:** This prediction is based only on statistical patterns in `water_potability.csv` "
                "and is **NOT** proof of real-world drinking water safety. Always rely on certified laboratory testing."
            )

            if prob_non_potable is not None and prob_potable is not None:
                p_col1, p_col2 = st.columns(2)
                with p_col1:
                    st.write(f"**0 - Non-potable Confidence:** {prob_non_potable * 100:.2f}%")
                    st.progress(prob_non_potable)
                with p_col2:
                    st.write(f"**1 - Potable Confidence:** {prob_potable * 100:.2f}%")
                    st.progress(prob_potable)

            # Input summary + median comparison chart
            res_left, res_right = st.columns([1, 1.15])

            summary_rows = []
            diff_names = []
            diff_pcts = []
            for col in feature_order:
                median_val = median_defaults[col]
                if col in missing_fields:
                    display_val = "Missing (Imputed)"
                    pct_diff = 0.0
                else:
                    display_val = str(round(row_data[col], 2))
                    pct_diff = ((row_data[col] - median_val) / median_val) * 100.0 if median_val != 0 else 0.0
                summary_rows.append({
                    "Feature": col,
                    "Entered Value": display_val,
                    "Dataset Median": median_val,
                    "Unit": FEATURE_DETAILS[col]["unit"],
                })
                diff_names.append(col)
                diff_pcts.append(round(pct_diff, 1))

            with res_left:
                st.markdown("#### Input Summary")
                st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

            with res_right:
                st.markdown("#### Your Input vs Dataset Medians (% Difference)")
                fig_diff, ax_diff = plt.subplots(figsize=(6.2, 4.0))
                bar_colors = ["#1976d2" if val >= 0 else "#ef6c00" for val in diff_pcts]
                ax_diff.barh(diff_names, diff_pcts, color=bar_colors)
                ax_diff.axvline(0, color="black", linewidth=0.9)
                ax_diff.set_xlabel("% Difference from Dataset Median")
                ax_diff.set_title("How This Water Sample Compares to Median Readings")
                ax_diff.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig_diff)
                plt.close(fig_diff)

            # Downloadable prediction report CSV
            export_df = input_df.copy()
            for col in missing_fields:
                export_df[col] = "Missing (Imputed)"
            export_df["Decision_Threshold"] = active_threshold
            export_df["Predicted_Potability"] = prediction
            export_df["Predicted_Label"] = "Potable (1)" if prediction == 1 else "Non-potable (0)"
            if prob_non_potable is not None:
                export_df["Prob_Non_Potable_0"] = round(prob_non_potable, 4)
                export_df["Prob_Potable_1"] = round(prob_potable, 4)

            st.download_button(
                label="📥 Download Prediction Report (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="water_quality_prediction_result.csv",
                mime="text/csv",
            )

        except Exception as error:
            st.error(f"Prediction failed due to an input error: {error}")


# ---------------------------------------------------------
# 6. Page 3: DATASET ANALYSIS
# ---------------------------------------------------------
elif page == "Dataset Analysis":
    st.subheader("Interactive Dataset Analysis")

    if df is None:
        st.error(data_error)
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_metric_card("Dataset Rows", f"{df.shape[0]:,}")
    with c2:
        show_metric_card("Dataset Columns", str(df.shape[1]))
    with c3:
        show_metric_card("Missing Cells", f"{int(df.isnull().sum().sum()):,}")
    with c4:
        show_metric_card("Duplicates", str(int(df.duplicated().sum())))

    tab_data, tab_dist, tab_corr = st.tabs([
        "📋 Data Explorer",
        "📊 Feature Distributions",
        "🔥 Correlations & Missing Data",
    ])

    with tab_data:
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            class_filter = st.selectbox(
                "Filter samples by Potability",
                ["All Samples", "0 - Non-potable Only", "1 - Potable Only"],
            )
        with filter_col2:
            preview_rows = st.slider("Number of rows to display", min_value=5, max_value=50, value=10, step=5)

        if class_filter == "0 - Non-potable Only":
            filtered_df = df[df["Potability"] == 0]
        elif class_filter == "1 - Potable Only":
            filtered_df = df[df["Potability"] == 1]
        else:
            filtered_df = df

        st.write(f"Showing **{min(preview_rows, len(filtered_df))}** of **{len(filtered_df):,}** matching rows:")
        st.dataframe(filtered_df.head(preview_rows))

        if st.checkbox("Show Statistical Summary (`describe()`) for filtered data"):
            st.dataframe(filtered_df.describe().T.round(2))

    with tab_dist:
        dist_col1, dist_col2 = st.columns(2)
        with dist_col1:
            selected_feature = st.selectbox("Choose a water measurement", EXPECTED_FEATURES)
        with dist_col2:
            plot_mode = st.radio(
                "Chart View",
                ["Histogram + Boxplot", "Potable vs Non-potable Overlay"],
                horizontal=True,
            )

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            show_metric_card("Mean", f"{df[selected_feature].mean():.2f}")
        with s2:
            show_metric_card("Median", f"{df[selected_feature].median():.2f}")
        with s3:
            show_metric_card("Minimum", f"{df[selected_feature].min():.2f}")
        with s4:
            show_metric_card("Maximum", f"{df[selected_feature].max():.2f}")

        if plot_mode == "Histogram + Boxplot":
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
                sns.histplot(df[selected_feature].dropna(), kde=True, color="#1976d2", bins=25, ax=ax_hist)
                ax_hist.set_title(f"Distribution of {selected_feature}")
                plt.tight_layout()
                st.pyplot(fig_hist)
                plt.close(fig_hist)

            with chart_col2:
                fig_box, ax_box = plt.subplots(figsize=(6, 4))
                sns.boxplot(
                    x="Potability",
                    y=selected_feature,
                    data=df,
                    hue="Potability",
                    palette=["#e65100", "#2e7d32"],
                    legend=False,
                    ax=ax_box,
                )
                ax_box.set_xticks([0, 1])
                ax_box.set_xticklabels(["Non-potable (0)", "Potable (1)"])
                ax_box.set_title(f"{selected_feature} by Potability")
                plt.tight_layout()
                st.pyplot(fig_box)
                plt.close(fig_box)
        else:
            fig_ov, ax_ov = plt.subplots(figsize=(8.5, 4.2))
            sns.kdeplot(df[df["Potability"] == 0][selected_feature].dropna(), label="Non-potable (0)", color="#e65100", fill=True, alpha=0.3, ax=ax_ov)
            sns.kdeplot(df[df["Potability"] == 1][selected_feature].dropna(), label="Potable (1)", color="#2e7d32", fill=True, alpha=0.3, ax=ax_ov)
            ax_ov.set_title(f"{selected_feature} Distribution Overlap: Non-potable vs Potable")
            ax_ov.legend()
            plt.tight_layout()
            st.pyplot(fig_ov)
            plt.close(fig_ov)

    with tab_corr:
        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("#### Missing Values Summary")
            missing_df = pd.DataFrame({
                "Feature": df.columns,
                "Missing Count": df.isnull().sum().values,
                "Missing (%)": (df.isnull().mean().values * 100).round(2),
            })
            st.dataframe(missing_df, hide_index=True)

            missing_only = missing_df[missing_df["Missing Count"] > 0]
            fig_miss, ax_miss = plt.subplots(figsize=(6, 3.3))
            sns.barplot(data=missing_only, x="Feature", y="Missing Count", color="#1976d2", ax=ax_miss)
            ax_miss.set_title("Missing Values by Column")
            plt.tight_layout()
            st.pyplot(fig_miss)
            plt.close(fig_miss)

        with right_col:
            st.markdown("#### Feature Correlation Heatmap")
            palette_choice = st.selectbox("Heatmap Color Theme", ["coolwarm", "Blues", "RdBu_r"])
            fig_corr, ax_corr = plt.subplots(figsize=(7.5, 5.5))
            sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap=palette_choice, center=0, ax=ax_corr)
            ax_corr.set_title("Correlation Matrix")
            plt.tight_layout()
            st.pyplot(fig_corr)
            plt.close(fig_corr)


# ---------------------------------------------------------
# 7. Page 4: MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":
    st.subheader("Model Evaluation & Comparison")

    if model_bundle is None:
        st.warning(model_message)
        st.stop()

    best_name = model_bundle.get("best_model_name", "Selected Model")
    cv_f1 = model_bundle.get("cv_f1_score")
    default_t = model_bundle.get("default_threshold", 0.50)
    selected_t = model_bundle.get("selected_threshold", 0.50)
    test_metrics = model_bundle.get("test_metrics")
    comparison_rows = model_bundle.get("comparison_rows")
    cm = model_bundle.get("confusion_matrix")
    report_dict = model_bundle.get("classification_report")
    alt_report_dict = model_bundle.get("alt_classification_report")
    fi_rows = model_bundle.get("feature_importance_rows")
    perm_rows = model_bundle.get("perm_importance_rows")
    thresh_exp = model_bundle.get("threshold_experiment")

    comparison_df = pd.DataFrame(comparison_rows) if comparison_rows else None
    fi_df = pd.DataFrame(fi_rows) if fi_rows else None
    perm_df = pd.DataFrame(perm_rows) if perm_rows else None

    st.write(
        f"**Selected Best Model (GridSearchCV tuned):** `{best_name}`"
        + (f" | **Tuned CV F1-Score:** `{cv_f1:.4f}`" if cv_f1 else "")
        + f" | **Default Threshold:** `{default_t:.2f}` | **CV-Selected Threshold:** `{selected_t:.2f}`"
    )

    if test_metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            show_metric_card("Test Accuracy", f"{test_metrics['Accuracy']:.4f}")
        with m2:
            show_metric_card("Test Precision", f"{test_metrics['Precision']:.4f}")
        with m3:
            show_metric_card("Test Recall", f"{test_metrics['Recall']:.4f}")
        with m4:
            show_metric_card("Test F1-Score", f"{test_metrics['F1-Score']:.4f}")
        with m5:
            show_metric_card("Test ROC-AUC", f"{test_metrics['ROC-AUC']:.4f}")

    tab_comp, tab_cm, tab_fi = st.tabs([
        "📈 Model Comparison",
        "🎯 Confusion Matrix & Threshold Study",
        "⭐ Feature Importance",
    ])

    with tab_comp:
        if comparison_df is not None and not comparison_df.empty:
            sort_metric = st.selectbox(
                "Sort & Highlight Metric",
                ["F1-Score", "ROC-AUC", "Accuracy", "Precision", "Recall"],
            )
            sorted_comp = comparison_df.sort_values(by=sort_metric, ascending=False).reset_index(drop=True)
            st.dataframe(sorted_comp, hide_index=True)

            view_type = st.radio(
                "Chart Mode",
                ["All 5 Metrics Grouped", f"Single Metric ({sort_metric})"],
                horizontal=True,
            )

            if view_type == "All 5 Metrics Grouped":
                melted = sorted_comp.melt(
                    id_vars="Model Name",
                    value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_comp, ax_comp = plt.subplots(figsize=(10, 4.5))
                sns.barplot(data=melted, x="Model Name", y="Score", hue="Metric", palette="Blues_d", ax=ax_comp)
                ax_comp.set_title("5-Fold Stratified Cross-Validation Comparison")
                ax_comp.set_ylim(0, 0.85)
                plt.xticks(rotation=12)
                plt.tight_layout()
                st.pyplot(fig_comp)
                plt.close(fig_comp)
            else:
                fig_single, ax_single = plt.subplots(figsize=(8.5, 4.0))
                sns.barplot(data=sorted_comp, x=sort_metric, y="Model Name", color="#1976d2", ax=ax_single)
                ax_single.set_title(f"Models Ranked by {sort_metric} (5-Fold CV)")
                ax_single.set_xlim(0, 0.85)
                plt.tight_layout()
                st.pyplot(fig_single)
                plt.close(fig_single)
        else:
            st.info("Model comparison table was not saved in the model file.")

    with tab_cm:
        left_perf, right_perf = st.columns(2)
        with left_perf:
            st.markdown("#### Primary Model Confusion Matrix (Threshold = 0.50)")
            if cm is not None:
                plot_confusion_matrix_chart(cm, f"Confusion Matrix - Primary {best_name}", cmap="Blues")
                tn, fp, fn, tp = np.array(cm).ravel()
                st.write(
                    f"- **True Negatives (TN):** `{tn}` (Correct Non-potable)\n"
                    f"- **False Positives (FP):** `{fp}` (Wrongly marked Potable)\n"
                    f"- **False Negatives (FN):** `{fn}` (Missed Potable)\n"
                    f"- **True Positives (TP):** `{tp}` (Correct Potable)"
                )
            else:
                st.info("Confusion matrix not saved in the model file.")

        with right_perf:
            st.markdown("#### Classification Report (Test Set)")
            if report_dict is not None:
                report_df = pd.DataFrame(report_dict).T.round(4)
                st.dataframe(report_df)
            else:
                st.info("Classification report not saved in the model file.")

        # Additional Honest Experiment: Threshold Tradeoff Study
        if thresh_exp is not None:
            st.markdown("---")
            st.markdown("#### Threshold Optimization Experiment (Selected Strictly on Training CV)")
            alt_t = thresh_exp["alt_threshold"]
            alt_m = thresh_exp["alt_test_metrics"]
            alt_cm = thresh_exp["alt_confusion_matrix"]
            cv_thresh_rows = thresh_exp.get("cv_rows", [])

            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.write(
                    f"At the default `0.50` threshold, potable recall is `{test_metrics['Recall']*100:.2f}%` "
                    f"because overlapping classes and class imbalance (~61% vs ~39%) pull borderline probabilities below `0.50`. "
                    f"Using 5-fold out-of-fold CV on **training data only** (`X_train`), threshold `{alt_t:.2f}` achieved the highest CV F1-Score."
                )
                compare_tbl = pd.DataFrame([
                    {"Configuration": f"Primary ({best_name}, thresh=0.50)", "Accuracy": test_metrics["Accuracy"], "Precision": test_metrics["Precision"], "Recall": test_metrics["Recall"], "F1-Score": test_metrics["F1-Score"]},
                    {"Configuration": f"CV-Selected (thresh={alt_t:.2f})", "Accuracy": alt_m["Accuracy"], "Precision": alt_m["Precision"], "Recall": alt_m["Recall"], "F1-Score": alt_m["F1-Score"]},
                ])
                st.dataframe(compare_tbl, hide_index=True)
                if cv_thresh_rows:
                    with st.expander("View 5-Fold Training CV Threshold Sweep (`X_train` only)"):
                        st.dataframe(pd.DataFrame(cv_thresh_rows), hide_index=True)
                if alt_report_dict is not None:
                    with st.expander(f"View Test Classification Report at Threshold = {alt_t:.2f}"):
                        st.dataframe(pd.DataFrame(alt_report_dict).T.round(4))
                st.caption("Trade-off note: Lowering the threshold raises Recall, but increases False Positives (marking non-potable water as Potable). Higher recall does NOT mean safer water.")

            with exp_col2:
                plot_confusion_matrix_chart(alt_cm, f"CV-Selected Threshold ({alt_t:.2f}) Test Confusion Matrix", cmap="Oranges")

    with tab_fi:
        imp_choice = st.radio(
            "Select Importance Method",
            ["Model Feature Importance (Training)", "Permutation Importance (Test-Set Diagnostic Only)"],
            horizontal=True,
        )

        chosen_df = fi_df if imp_choice == "Model Feature Importance (Training)" else perm_df
        if chosen_df is not None and not chosen_df.empty:
            score_column = chosen_df.columns[1]
            c_left, c_right = st.columns([1.3, 1])
            with c_left:
                fig_fi, ax_fi = plt.subplots(figsize=(7.5, 4.3))
                sns.barplot(data=chosen_df, x=score_column, y="Feature", color="#1976d2", ax=ax_fi)
                ax_fi.set_title(f"{imp_choice} ({best_name})")
                plt.tight_layout()
                st.pyplot(fig_fi)
                plt.close(fig_fi)
            with c_right:
                st.dataframe(chosen_df, hide_index=True)
            st.caption("Note: Feature importance reflects predictive contribution in this dataset, not scientific causation.")
        else:
            st.info("Feature importance table not available.")


# ---------------------------------------------------------
# 8. Page 5: ABOUT PROJECT
# ---------------------------------------------------------
elif page == "About Project":
    st.subheader("About This Project")

    with st.expander("1. Problem Statement & Objectives", expanded=True):
        st.markdown(
            """
            - **Problem Statement:** Water potability depends on several chemical and physical properties working together. Raw datasets include missing entries and imbalanced classes, making manual interpretation unreliable.
            - **Objectives:**
              1. Inspect and analyze `water_potability.csv` (missing values, duplicates, class imbalance, correlations).
              2. Prevent data leakage using stratified `train_test_split` and Scikit-learn `Pipeline` preprocessing.
              3. Compare 5 classification models using 5-fold Stratified CV **F1-Score**.
              4. Tune the best model with `GridSearchCV` and evaluate once on the untouched test set.
              5. Deploy an interactive Streamlit dashboard for educational screening and visualization.
            """
        )

    with st.expander("2. Dataset Features Reference (Calculated Live from CSV)", expanded=True):
        feature_rows = []
        for col, info in FEATURE_DETAILS.items():
            if df is not None and col in df.columns:
                missing_text = f"{int(df[col].isnull().sum())} missing"
                median_text = f"{df[col].median():.2f}"
            else:
                missing_text = "Unknown"
                median_text = "N/A"
            feature_rows.append({
                "Column Name": col,
                "Description": info["desc"],
                "Unit": info["unit"],
                "Median": median_text,
                "Missing Values": missing_text,
            })

        target_missing = f"{int(df['Potability'].isnull().sum())} missing" if (df is not None and "Potability" in df.columns) else "Unknown"
        feature_rows.append({
            "Column Name": "Potability",
            "Description": "Target label: 0 = Non-potable, 1 = Potable",
            "Unit": "Binary (0/1)",
            "Median": "0 / 1",
            "Missing Values": target_missing,
        })
        st.dataframe(pd.DataFrame(feature_rows), hide_index=True)

    with st.expander("3. Viva Quick Notes, Environment & Limitations"):
        env_info = model_bundle.get("environment", {}) if model_bundle is not None else {}
        if env_info:
            st.write(
                f"**Tested Model Environment:** Python `{env_info.get('python', 'N/A')}` | "
                f"scikit-learn `{env_info.get('scikit_learn', 'N/A')}` | "
                f"pandas `{env_info.get('pandas', 'N/A')}` | "
                f"joblib `{env_info.get('joblib', 'N/A')}`"
            )
        st.markdown(
            """
            - **Why F1-Score instead of Accuracy?** Classes are uneven (~61% Non-potable vs ~39% Potable), so F1-Score balances Precision and Recall fairly.
            - **Why `Pipeline`?** Keeping `SimpleImputer(strategy="median")` inside the `Pipeline` prevents test-set medians from leaking into training.
            - **Limitations:** Chemical features overlap heavily across classes, missing entries are imputed, and biological/toxic indicators (bacteria, viruses, lead, arsenic) are not included in this dataset.
            - **Conclusion:** Useful for educational early screening only — certified laboratory testing is always required for real drinking-water safety.
            """
        )
