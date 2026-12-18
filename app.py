from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# PATHS & SCHEMA CONSTANTS
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression_model.joblib"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest_model.joblib"
COMPARISON_CSV_PATH = RESULTS_DIR / "model_comparison.csv"

FEATURE_COLUMNS: list[str] = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

GENDER_OPTIONS: tuple[str, ...] = ("Female", "Male", "Other")
SMOKING_HISTORY_OPTIONS: tuple[str, ...] = (
    "never",
    "No Info",
    "current",
    "former",
    "ever",
    "not current",
)

SMOKING_DISPLAY_LABELS: dict[str, str] = {
    "never": "Never",
    "No Info": "No Info",
    "current": "Current",
    "former": "Former",
    "ever": "Ever",
    "not current": "Not Current",
}

BINARY_DISPLAY_LABELS: dict[int, str] = {
    0: "No (0)",
    1: "Yes (1)",
}

REQUIRED_METRIC_COLUMNS: list[str] = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
]

DEFAULT_PATIENT_INPUTS: dict[str, Any] = {
    "gender": "Female",
    "age": 30.0,
    "hypertension": 0,
    "heart_disease": 0,
    "smoking_history": "never",
    "bmi": 25.0,
    "HbA1c_level": 5.5,
    "blood_glucose_level": 100,
}

SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "Low-Risk Profile": {
        "gender": "Female",
        "age": 28.0,
        "hypertension": 0,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 22.4,
        "HbA1c_level": 5.1,
        "blood_glucose_level": 92,
    },
    "Elevated-Risk Profile": {
        "gender": "Male",
        "age": 64.0,
        "hypertension": 1,
        "heart_disease": 1,
        "smoking_history": "former",
        "bmi": 34.2,
        "HbA1c_level": 8.1,
        "blood_glucose_level": 235,
    },
    "Default Values": DEFAULT_PATIENT_INPUTS,
}

WIDGET_KEYS: dict[str, str] = {
    "gender": "input_gender",
    "age": "input_age",
    "hypertension": "input_hypertension",
    "heart_disease": "input_heart_disease",
    "smoking_history": "input_smoking_history",
    "bmi": "input_bmi",
    "HbA1c_level": "input_hba1c",
    "blood_glucose_level": "input_glucose",
}


# ---------------------------------------------------------------------------
# VALIDATION, DATA PREPARATION, MODEL LOADING & PREDICTION HELPERS
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a real, finite int or float (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_patient_inputs(patient_data: dict[str, Any]) -> list[str]:
    """Validate all eight patient input features and return any error messages."""
    errors: list[str] = []

    missing = [col for col in FEATURE_COLUMNS if col not in patient_data]
    if missing:
        errors.append(f"Missing required input features: {', '.join(missing)}.")
        return errors

    gender = patient_data["gender"]
    if not isinstance(gender, str) or gender not in GENDER_OPTIONS:
        errors.append(
            f"Gender must be one of: {', '.join(GENDER_OPTIONS)}."
        )

    smoking = patient_data["smoking_history"]
    if not isinstance(smoking, str) or smoking not in SMOKING_HISTORY_OPTIONS:
        errors.append(
            f"Smoking history must be one of: {', '.join(SMOKING_HISTORY_OPTIONS)}."
        )

    for binary_col, label in (
        ("hypertension", "Hypertension"),
        ("heart_disease", "Heart Disease"),
    ):
        val = patient_data[binary_col]
        if isinstance(val, bool) or val not in (0, 1):
            errors.append(f"{label} must be 0 (No) or 1 (Yes).")

    age = patient_data["age"]
    if not _is_finite_number(age) or not (0.0 < float(age) <= 120.0):
        errors.append("Age must be a finite number greater than 0 and at most 120 years.")

    bmi = patient_data["bmi"]
    if not _is_finite_number(bmi) or not (5.0 <= float(bmi) <= 100.0):
        errors.append("BMI must be between 5.0 and 100.0 kg/m^2.")

    hba1c = patient_data["HbA1c_level"]
    if not _is_finite_number(hba1c) or not (3.0 <= float(hba1c) <= 20.0):
        errors.append("HbA1c Level must be between 3.0% and 20.0%.")

    glucose = patient_data["blood_glucose_level"]
    if not _is_finite_number(glucose) or not (50 <= float(glucose) <= 500):
        errors.append("Blood Glucose Level must be between 50 and 500 mg/dL.")
    elif float(glucose) != int(glucose):
        errors.append("Blood Glucose Level must be a whole number (integer mg/dL).")

    return errors


def build_feature_dataframe(patient_data: dict[str, Any]) -> pd.DataFrame:
    """Create a typed single-row DataFrame matching the training feature schema."""
    validation_errors = validate_patient_inputs(patient_data)
    if validation_errors:
        raise ValueError(" ".join(validation_errors))

    row = {
        "gender": str(patient_data["gender"]),
        "age": float(patient_data["age"]),
        "hypertension": int(patient_data["hypertension"]),
        "heart_disease": int(patient_data["heart_disease"]),
        "smoking_history": str(patient_data["smoking_history"]),
        "bmi": float(patient_data["bmi"]),
        "HbA1c_level": float(patient_data["HbA1c_level"]),
        "blood_glucose_level": int(patient_data["blood_glucose_level"]),
    }

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    return df.astype(
        {
            "gender": "object",
            "age": "float64",
            "hypertension": "int64",
            "heart_disease": "int64",
            "smoking_history": "object",
            "bmi": "float64",
            "HbA1c_level": "float64",
            "blood_glucose_level": "int64",
        }
    )


def _load_single_model(model_path: Path, model_label: str) -> Any:
    """Load and validate a single serialized scikit-learn pipeline."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"{model_label} model file was not found at: {model_path}"
        )

    try:
        model = joblib.load(model_path)
    except AttributeError as exc:
        raise RuntimeError(
            f"Failed to deserialize {model_label} due to a library version mismatch "
            f"(expected scikit-learn==1.6.1). Details: {exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {model_label} from {model_path}: {exc}"
        ) from exc

    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise TypeError(
            f"Loaded object for {model_label} does not implement predict/predict_proba."
        )
    return model


def load_trained_models(
    logistic_path: Path = LOGISTIC_MODEL_PATH,
    random_forest_path: Path = RANDOM_FOREST_MODEL_PATH,
) -> tuple[Any, Any]:
    """Load both pre-trained models from paths relative to the project root."""
    logistic_model = _load_single_model(logistic_path, "Logistic Regression")
    random_forest_model = _load_single_model(random_forest_path, "Random Forest")
    return logistic_model, random_forest_model


def load_evaluation_metrics(csv_path: Path = COMPARISON_CSV_PATH) -> pd.DataFrame:
    """Load and validate model evaluation metrics from the comparison CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Comparison metrics file not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Comparison metrics CSV is empty.")

    missing_cols = [col for col in REQUIRED_METRIC_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Comparison CSV is missing required columns: {', '.join(missing_cols)}"
        )

    cleaned = df[REQUIRED_METRIC_COLUMNS].copy()
    for metric_col in ("Accuracy", "Precision", "Recall", "F1 Score"):
        cleaned[metric_col] = pd.to_numeric(cleaned[metric_col], errors="raise")

    return cleaned


def generate_prediction(
    model: Any,
    input_df: pd.DataFrame,
    model_name: str,
) -> dict[str, Any]:
    """Run class prediction and positive-class probability estimation."""
    pred_values = model.predict(input_df)
    proba_matrix = model.predict_proba(input_df)

    if len(pred_values) == 0 or len(proba_matrix) == 0:
        raise ValueError(f"{model_name} returned an empty prediction.")

    prediction = int(pred_values[0])
    probabilities = proba_matrix[0]

    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes or len(probabilities) != len(classes):
        raise ValueError(
            f"{model_name} has unexpected class probabilities (classes={classes})."
        )

    pos_idx = classes.index(1)
    positive_prob = float(probabilities[pos_idx])
    negative_prob = float(1.0 - positive_prob)
    if 0 in classes:
        negative_prob = float(probabilities[classes.index(0)])

    label = "Diabetes" if prediction == 1 else "No Diabetes"
    status_text = (
        "Positive — Diabetes Predicted"
        if prediction == 1
        else "Negative — No Diabetes Predicted"
    )

    return {
        "model_name": model_name,
        "prediction": prediction,
        "label": label,
        "status_text": status_text,
        "positive_probability": positive_prob,
        "negative_probability": negative_prob,
    }


@st.cache_resource(show_spinner="Loading pre-trained models...")
def get_cached_models() -> tuple[Any, Any]:
    """Cached wrapper around load_trained_models for Streamlit reruns."""
    return load_trained_models()


@st.cache_data(show_spinner=False)
def get_cached_metrics() -> pd.DataFrame:
    """Cached wrapper around load_evaluation_metrics for Streamlit reruns."""
    return load_evaluation_metrics()


# ---------------------------------------------------------------------------
# UI STYLING & STATE HELPERS
# ---------------------------------------------------------------------------


def inject_custom_styles() -> None:
    """Apply subtle, theme-compatible CSS polish for banners and badges."""
    st.markdown(
        """
        <style>
            .hero-banner {
                padding: 1.25rem 1.5rem;
                border-radius: 0.75rem;
                border: 1px solid rgba(128, 128, 128, 0.25);
                background: linear-gradient(
                    135deg,
                    rgba(14, 165, 233, 0.10),
                    rgba(16, 185, 129, 0.08)
                );
                margin-bottom: 1rem;
            }
            .hero-title {
                margin: 0 0 0.35rem 0;
                font-size: 1.95rem;
                font-weight: 700;
                line-height: 1.2;
            }
            .hero-subtitle {
                margin: 0;
                opacity: 0.88;
                font-size: 1rem;
                line-height: 1.5;
            }
            .badge-positive {
                display: inline-block;
                padding: 0.35rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
                background-color: rgba(239, 68, 68, 0.15);
                color: #ef4444;
                border: 1px solid rgba(239, 68, 68, 0.45);
                margin-bottom: 0.5rem;
            }
            .badge-negative {
                display: inline-block;
                padding: 0.35rem 0.75rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.88rem;
                background-color: rgba(16, 185, 129, 0.15);
                color: #10b981;
                border: 1px solid rgba(16, 185, 129, 0.45);
                margin-bottom: 0.5rem;
            }
            .muted-caption {
                font-size: 0.85rem;
                opacity: 0.78;
                margin-top: 0.25rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Ensure widget keys exist in session_state before rendering inputs."""
    for field_name, widget_key in WIDGET_KEYS.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = DEFAULT_PATIENT_INPUTS[field_name]


def apply_sample_profile(profile_name: str) -> None:
    """Update form widget keys with a predefined patient sample profile."""
    profile = SAMPLE_PROFILES[profile_name]
    for field_name, widget_key in WIDGET_KEYS.items():
        st.session_state[widget_key] = profile[field_name]


# ---------------------------------------------------------------------------
# UI RENDERING SECTIONS
# ---------------------------------------------------------------------------


def render_sidebar() -> None:
    """Render sidebar quick presets, pipeline details, and educational notice."""
    with st.sidebar:
        st.header("Quick Sample Profiles")
        st.caption(
            "Populate the input form with an example profile to test both models."
        )
        for profile_name in SAMPLE_PROFILES:
            st.button(
                profile_name,
                key=f"btn_{profile_name.lower().replace(' ', '_')}",
                on_click=apply_sample_profile,
                args=(profile_name,),
                width="stretch",
            )

        st.divider()
        st.subheader("Pipeline Overview")
        st.markdown(
            "- **Algorithms:** Logistic Regression & Random Forest (`n_estimators=100`)\n"
            "- **Numeric Scaling:** `StandardScaler` on 6 numeric features\n"
            "- **Categorical Encoding:** `OneHotEncoder(handle_unknown='ignore')` on "
            "`gender` & `smoking_history`\n"
            "- **Input Features:** 8 patient attributes"
        )

        st.divider()
        st.warning(
            "**Educational Disclaimer:** This application demonstrates machine learning "
            "model predictions and is **not** a clinical or diagnostic tool."
        )


def render_header() -> None:
    """Render the hero project title and description."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🩺 Diabetes Prediction & Model Comparison System</div>
            <p class="hero-subtitle">
                An educational machine learning application that compares predictions and
                positive-class probabilities from pre-trained <strong>Logistic Regression</strong>
                and <strong>Random Forest Classifier</strong> pipelines across eight patient
                demographic and clinical indicators.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_form() -> tuple[bool, dict[str, Any]]:
    """Render the 8-feature patient form and return submission status + inputs."""
    st.subheader("Patient Information Input")
    st.caption(
        "Enter all eight demographic, lifestyle, and clinical measurements below, "
        "then select **Predict Diabetes** to compare both models."
    )

    with st.form("prediction_form"):
        col_demo, col_clinical = st.columns(2, gap="large")

        with col_demo:
            st.markdown("#### Demographics & Medical History")
            gender = st.selectbox(
                "Gender",
                options=list(GENDER_OPTIONS),
                key=WIDGET_KEYS["gender"],
                help="Biological gender category recorded in the training dataset.",
            )

            age = st.number_input(
                "Age (years)",
                min_value=0.0,
                max_value=120.0,
                step=1.0,
                format="%.1f",
                key=WIDGET_KEYS["age"],
                help="Patient age in years (must be > 0 and <= 120; decimals supported for infants).",
            )

            hypertension = st.selectbox(
                "Hypertension",
                options=[0, 1],
                format_func=lambda x: BINARY_DISPLAY_LABELS[x],
                key=WIDGET_KEYS["hypertension"],
                help="Whether the patient has diagnosed hypertension (0 = No, 1 = Yes).",
            )

            heart_disease = st.selectbox(
                "Heart Disease",
                options=[0, 1],
                format_func=lambda x: BINARY_DISPLAY_LABELS[x],
                key=WIDGET_KEYS["heart_disease"],
                help="Whether the patient has diagnosed heart disease (0 = No, 1 = Yes).",
            )

        with col_clinical:
            st.markdown("#### Lifestyle & Clinical Measurements")
            smoking_history = st.selectbox(
                "Smoking History",
                options=list(SMOKING_HISTORY_OPTIONS),
                format_func=lambda x: SMOKING_DISPLAY_LABELS.get(x, x),
                key=WIDGET_KEYS["smoking_history"],
                help="Smoking status category matching the training dataset.",
            )

            bmi = st.number_input(
                "Body Mass Index (BMI, kg/m²)",
                min_value=5.0,
                max_value=100.0,
                step=0.1,
                format="%.1f",
                key=WIDGET_KEYS["bmi"],
                help="Typical adult range is 18.5–24.9 kg/m²; accepted range is 5.0–100.0.",
            )

            hba1c = st.number_input(
                "HbA1c Level (%)",
                min_value=3.0,
                max_value=20.0,
                step=0.1,
                format="%.1f",
                key=WIDGET_KEYS["HbA1c_level"],
                help="Glycated hemoglobin percentage over 2–3 months (accepted range: 3.0–20.0%).",
            )

            glucose = st.number_input(
                "Blood Glucose Level (mg/dL)",
                min_value=50,
                max_value=500,
                step=1,
                key=WIDGET_KEYS["blood_glucose_level"],
                help="Blood glucose concentration in mg/dL (accepted integer range: 50–500).",
            )

        submitted = st.form_submit_button(
            "Predict Diabetes",
            type="primary",
            width="stretch",
        )

    patient_data = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
    }
    return submitted, patient_data


def render_prediction_card(result: dict[str, Any], subtitle: str) -> None:
    """Render an individual model prediction card with probability gauge."""
    with st.container(border=True):
        st.markdown(f"### {result['model_name']}")
        badge_class = (
            "badge-positive" if result["prediction"] == 1 else "badge-negative"
        )
        st.markdown(
            f'<span class="{badge_class}">{result["status_text"]}</span>',
            unsafe_allow_html=True,
        )

        if result["prediction"] == 1:
            st.error(f"Predicted Class: **1 — {result['label']}**")
        else:
            st.success(f"Predicted Class: **0 — {result['label']}**")

        pos_pct = result["positive_probability"] * 100.0
        neg_pct = result["negative_probability"] * 100.0

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric(
                label="Positive-Class Probability",
                value=f"{pos_pct:.2f}%",
                help="Model-estimated probability of Diabetes (Class 1).",
            )
        with m_col2:
            st.metric(
                label="Negative-Class Probability",
                value=f"{neg_pct:.2f}%",
                help="Model-estimated probability of No Diabetes (Class 0).",
            )

        st.caption("Positive-class probability gauge")
        st.progress(min(max(result["positive_probability"], 0.0), 1.0))
        st.markdown(
            f'<div class="muted-caption">{subtitle}</div>',
            unsafe_allow_html=True,
        )


def render_prediction_comparison(
    lr_result: dict[str, Any],
    rf_result: dict[str, Any],
    input_df: pd.DataFrame,
) -> None:
    """Render side-by-side prediction comparison table, agreement check, and chart."""
    st.subheader("Side-by-Side Prediction Comparison")

    agree = lr_result["prediction"] == rf_result["prediction"]
    prob_diff_pct = (
        abs(lr_result["positive_probability"] - rf_result["positive_probability"])
        * 100.0
    )

    if agree:
        st.success(
            f"**Model Consensus:** Both models predict **{lr_result['label']}** "
            f"(positive-class probability difference: **{prob_diff_pct:.2f} percentage points**)."
        )
    else:
        st.warning(
            f"**Model Disagreement:** Logistic Regression predicts **{lr_result['label']}** "
            f"({lr_result['positive_probability'] * 100:.2f}%), whereas Random Forest predicts "
            f"**{rf_result['label']}** ({rf_result['positive_probability'] * 100:.2f}%). "
            f"Probability gap: **{prob_diff_pct:.2f} percentage points**."
        )

    comp_col1, comp_col2 = st.columns([1.15, 1.0], gap="large")

    comparison_df = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "Predicted Class": r["prediction"],
                "Prediction Label": r["label"],
                "Diabetes Probability (%)": round(r["positive_probability"] * 100.0, 2),
                "No Diabetes Probability (%)": round(r["negative_probability"] * 100.0, 2),
            }
            for r in (lr_result, rf_result)
        ]
    )

    with comp_col1:
        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Predicted Class": st.column_config.NumberColumn(format="%d"),
                "Diabetes Probability (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "No Diabetes Probability (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        with st.expander("View Submitted Feature Payload & Data Types"):
            payload_view = pd.DataFrame(
                {
                    "Feature": input_df.columns,
                    "Submitted Value": [str(input_df.iloc[0][c]) for c in input_df.columns],
                    "Dtype": [str(input_df[c].dtype) for c in input_df.columns],
                }
            )
            st.dataframe(payload_view, width="stretch", hide_index=True)

    with comp_col2:
        bars = (
            alt.Chart(comparison_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
            .encode(
                x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "Diabetes Probability (%):Q",
                    scale=alt.Scale(domain=[0, 100]),
                    title="Diabetes Probability (%)",
                ),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["Logistic Regression", "Random Forest"],
                        range=["#0ea5e9", "#10b981"],
                    ),
                    legend=None,
                ),
                tooltip=[
                    "Model:N",
                    "Prediction Label:N",
                    alt.Tooltip("Diabetes Probability (%):Q", format=".2f"),
                    alt.Tooltip("No Diabetes Probability (%):Q", format=".2f"),
                ],
            )
        )
        threshold_rule = (
            alt.Chart(pd.DataFrame({"threshold": [50]}))
            .mark_rule(strokeDash=[5, 4], color="#f59e0b", strokeWidth=2)
            .encode(y="threshold:Q")
        )
        prob_chart = (bars + threshold_rule).properties(
            height=250,
            title="Positive-Class Probability vs. 50% Threshold",
        )
        st.altair_chart(prob_chart, width="stretch")


def render_evaluation_section(
    metrics_df: pd.DataFrame | None,
    metrics_error: str | None,
) -> None:
    """Render evaluation metrics loaded from results/model_comparison.csv."""
    st.subheader("Model Evaluation Metrics (Test Set Benchmark)")

    if metrics_error is not None or metrics_df is None:
        st.warning(
            f"Evaluation metrics could not be loaded from `results/model_comparison.csv`: "
            f"{metrics_error}"
        )
        return

    st.caption(
        "Evaluation metrics loaded directly from `results/model_comparison.csv` "
        "(values shown on a 0–100% scale)."
    )

    if {"Logistic Regression", "Random Forest"}.issubset(set(metrics_df["Model"])):
        lr_row = metrics_df.loc[metrics_df["Model"] == "Logistic Regression"].iloc[0]
        rf_row = metrics_df.loc[metrics_df["Model"] == "Random Forest"].iloc[0]

        kpi_cols = st.columns(4)
        for col, metric_name in zip(
            kpi_cols, ("Accuracy", "Precision", "Recall", "F1 Score")
        ):
            rf_val = float(rf_row[metric_name])
            lr_val = float(lr_row[metric_name])
            delta = rf_val - lr_val
            fmt = "{:.3f}%" if metric_name == "Accuracy" else "{:.2f}%"
            with col:
                st.metric(
                    label=f"Random Forest {metric_name}",
                    value=fmt.format(rf_val),
                    delta=f"{delta:+.2f}% vs. LR",
                    border=True,
                )

    formatted_df = metrics_df.copy()
    table_col, chart_col = st.columns([1.0, 1.2], gap="large")

    with table_col:
        st.dataframe(
            formatted_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.3f%%"),
                "Precision": st.column_config.NumberColumn(format="%.2f%%"),
                "Recall": st.column_config.NumberColumn(format="%.2f%%"),
                "F1 Score": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

    with chart_col:
        melted = metrics_df.melt(
            id_vars=["Model"],
            value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
            var_name="Metric",
            value_name="Score (%)",
        )
        eval_chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X(
                    "Metric:N",
                    sort=["Accuracy", "Precision", "Recall", "F1 Score"],
                    axis=alt.Axis(labelAngle=0),
                    title=None,
                ),
                xOffset="Model:N",
                y=alt.Y(
                    "Score (%):Q",
                    scale=alt.Scale(domain=[0, 100]),
                    title="Score (%)",
                ),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["Logistic Regression", "Random Forest"],
                        range=["#0ea5e9", "#10b981"],
                    ),
                ),
                tooltip=[
                    "Model:N",
                    "Metric:N",
                    alt.Tooltip("Score (%):Q", format=".3f"),
                ],
            )
            .properties(height=280, title="Logistic Regression vs. Random Forest")
        )
        st.altair_chart(eval_chart, width="stretch")


def render_medical_disclaimer() -> None:
    """Render the mandatory educational and non-diagnostic medical disclaimer."""
    st.info(
        "**Medical Disclaimer:** This application is an **educational machine learning project** "
        "built to compare Logistic Regression and Random Forest predictions on historical data. "
        "It is **not** a certified medical device or diagnostic tool, and its outputs must not "
        "be used for clinical decision-making, diagnosis, or treatment. Always consult a "
        "qualified healthcare professional for medical evaluation and advice."
    )


# ---------------------------------------------------------------------------
# APPLICATION ENTRYPOINT
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the Diabetes Prediction Streamlit application."""
    st.set_page_config(
        page_title="Diabetes Prediction System",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_styles()
    init_session_state()
    render_sidebar()
    render_header()

    try:
        logistic_model, random_forest_model = get_cached_models()
    except Exception as exc:
        st.error(f"Unable to load trained models: {exc}")
        st.info(
            "Verify that `models/logistic_regression_model.joblib` and "
            "`models/random_forest_model.joblib` exist and that dependencies from "
            "`requirements.txt` (including `scikit-learn==1.6.1`) are installed."
        )
        st.stop()

    metrics_df: pd.DataFrame | None = None
    metrics_error: str | None = None
    try:
        metrics_df = get_cached_metrics()
    except Exception as exc:
        metrics_error = str(exc)

    submitted, patient_data = render_input_form()

    if submitted:
        validation_errors = validate_patient_inputs(patient_data)
        if validation_errors:
            for err in validation_errors:
                st.error(f"Input validation error: {err}")
        else:
            try:
                input_df = build_feature_dataframe(patient_data)
                lr_result = generate_prediction(
                    logistic_model, input_df, "Logistic Regression"
                )
                rf_result = generate_prediction(
                    random_forest_model, input_df, "Random Forest"
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                st.divider()
                st.subheader("Model Prediction Results")
                card_lr, card_rf = st.columns(2, gap="large")
                with card_lr:
                    render_prediction_card(
                        lr_result,
                        "Linear classifier with StandardScaler + OneHotEncoder.",
                    )
                with card_rf:
                    render_prediction_card(
                        rf_result,
                        "Ensemble of 100 decision trees with StandardScaler + OneHotEncoder.",
                    )

                st.divider()
                render_prediction_comparison(lr_result, rf_result, input_df)

    st.divider()
    render_evaluation_section(metrics_df, metrics_error)
    st.divider()
    render_medical_disclaimer()


if __name__ == "__main__":
    main()
