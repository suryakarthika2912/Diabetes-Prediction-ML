# Diabetes Prediction & Model Comparison System

An educational machine learning web application built with **Streamlit** that compares **Logistic Regression** and **Random Forest Classifier** predictions for diabetes risk using eight patient demographic, lifestyle, and clinical features.

---

## Project Overview

This project serves a pre-trained dual-model inference and evaluation dashboard. Both classification pipelines were trained in Google Colab and exported as serialized `scikit-learn` (`1.6.1`) `Pipeline` objects, alongside test-set evaluation metrics saved in `results/model_comparison.csv`.

The Streamlit application (`app.py`) provides:
- Validated input collection for all eight patient features matching the exact training schema and data types.
- Real-time predictions and positive-class probability estimates from both **Logistic Regression** and **Random Forest**.
- Side-by-side prediction comparison with model consensus/disagreement detection and probability visualization.
- Test-set evaluation metrics and comparison charts loaded directly from `results/model_comparison.csv`.
- A clear medical disclaimer highlighting the educational nature of the project.

---

## Dataset Information

Both saved pipelines were fitted on **80,000 training records** (as recorded in the fitted `StandardScaler` state inside the serialized models) for binary diabetes classification:
- **Target Variable:** Binary diabetes indicator (`0` = No Diabetes, `1` = Diabetes)
- **Feature Count:** 8 input attributes (6 numeric features and 2 categorical features)

Summary statistics recorded by the fitted `StandardScaler` across the 80,000 training samples:
- `age`: mean ≈ `41.90`, std ≈ `22.53`
- `hypertension`: mean ≈ `0.0748`, std ≈ `0.2631`
- `heart_disease`: mean ≈ `0.0395`, std ≈ `0.1948`
- `bmi`: mean ≈ `27.32`, std ≈ `6.64`
- `HbA1c_level`: mean ≈ `5.53`, std ≈ `1.07`
- `blood_glucose_level`: mean ≈ `138.08`, std ≈ `40.66`

---

## Features Used

The inference DataFrame strictly enforces the exact feature order and data types expected by both `Pipeline` models:

| Feature Name | Data Type | Valid Values / App Bounds | Description |
| :--- | :--- | :--- | :--- |
| `gender` | `object` (`str`) | `"Female"`, `"Male"`, `"Other"` | Patient gender category |
| `age` | `float64` | `> 0.0` to `120.0` | Patient age in years |
| `hypertension` | `int64` | `0` (No) or `1` (Yes) | Hypertension diagnosis indicator |
| `heart_disease` | `int64` | `0` (No) or `1` (Yes) | Heart disease diagnosis indicator |
| `smoking_history` | `object` (`str`) | `"never"`, `"No Info"`, `"current"`, `"former"`, `"ever"`, `"not current"` | Patient smoking history category |
| `bmi` | `float64` | `5.0` to `100.0` | Body Mass Index (kg/m²) |
| `HbA1c_level` | `float64` | `3.0` to `20.0` | Glycated hemoglobin level (%) |
| `blood_glucose_level` | `int64` | `50` to `500` | Blood glucose concentration (mg/dL) |

---

## Data Preprocessing

Both serialized pipelines share an identical `ColumnTransformer` preprocessing step (`preprocessor`) prior to classification:

1. **Numerical Pipeline (`num`) — `StandardScaler()`**
   - Applied to: `age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`
   - Standardizes features by removing the training mean and scaling to unit variance.

2. **Categorical Pipeline (`cat`) — `OneHotEncoder(handle_unknown="ignore")`**
   - Applied to: `gender`, `smoking_history`
   - Encodes `gender` (3 categories) and `smoking_history` (6 categories) into 9 one-hot binary columns while safely ignoring unseen categories at inference time.

Combined, the preprocessor transforms the 8 raw input columns into a **15-feature** vector passed to the estimator.

---

## Machine Learning Algorithms

### 1. Logistic Regression (`models/logistic_regression_model.joblib`)
- Estimator: `LogisticRegression(max_iter=1000, random_state=42)` (`C=1.0`, `penalty="l2"`, `solver="lbfgs"`).
- Models the log-odds of diabetes as a linear combination of the 15 preprocessed features, producing calibrated linear decision boundaries and class probabilities via `predict_proba`.

### 2. Random Forest Classifier (`models/random_forest_model.joblib`)
- Estimator: `RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)` (`criterion="gini"`, `max_features="sqrt"`, `bootstrap=True`).
- An ensemble of 100 decision trees trained on bootstrap samples, capturing non-linear feature interactions (such as combined thresholds across `HbA1c_level`, `blood_glucose_level`, `age`, and `bmi`) and aggregating class probabilities across trees.

---

## Model Evaluation and Comparison

The table below reports the exact test-set evaluation metrics stored in `results/model_comparison.csv` (percentages on a `0–100` scale):

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 96.045 | 85.87 | 64.00 | 73.34 |
| **Random Forest** | 97.015 | 94.51 | 68.88 | 79.69 |

*(Exact unrounded CSV values — Logistic Regression: Accuracy `96.045`, Precision `85.87213891081295`, Recall `64.0`, F1 Score `73.34007414897202`; Random Forest: Accuracy `97.015`, Precision `94.51170298627926`, Recall `68.88235294117648`, F1 Score `79.68696835658388`.)*

### Comparison Highlights
- **Higher Overall Performance:** Random Forest outperforms Logistic Regression across all four recorded metrics (`+0.97` percentage points in Accuracy, `+8.64` pp in Precision, `+4.88` pp in Recall, and `+6.35` pp in F1 Score).
- **Precision vs. Recall Trade-off:** Both models achieve high Precision (`85.87%` and `94.51%`) relative to Recall (`64.00%` and `68.88%`), meaning positive predictions are fairly selective while some true diabetes cases may still be missed under the default `0.5` probability threshold.

---

## Project Folder Structure

```text
Diabetes_Prediction_Project/
│
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── logistic_regression_model.joblib
│   └── random_forest_model.joblib
│
├── results/
│   └── model_comparison.csv
│
└── venv/
```

---

## Installation Instructions

> **Compatibility Note:** Both saved `.joblib` pipelines were serialized with `scikit-learn==1.6.1` and NumPy 2.x. Installing the exact versions in `requirements.txt` prevents deserialization errors (such as `AttributeError: Can't get attribute '_RemainderColsList'`).

### Option 1: Using the Existing Virtual Environment (Windows PowerShell)

```powershell
cd D:\ProjectData\Diabetes_Prediction_Project
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option 2: Creating a Fresh Virtual Environment (Python 3.11)

```powershell
cd D:\ProjectData\Diabetes_Prediction_Project
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## How to Run the Streamlit Application

From the project root (`D:\ProjectData\Diabetes_Prediction_Project`):

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Or with the virtual environment activated:

```powershell
streamlit run app.py
```

Streamlit will start a local server (typically at `http://localhost:8501`) and open the dashboard in your browser.

---

## Technologies Used

- **Python 3.11**
- **Google Colab** (model training and serialization)
- **scikit-learn (`1.6.1`)** (preprocessing pipelines, Logistic Regression, Random Forest)
- **joblib** (model persistence and loading)
- **pandas & NumPy** (tabular data processing and schema enforcement)
- **Streamlit** (interactive web application interface)
- **Altair** (interactive probability and evaluation charts)

---

## Limitations and Medical Disclaimer

### Model Limitations
- **Moderate Recall:** With recall of `64.00%` (Logistic Regression) and `68.88%` (Random Forest), false negatives can occur; a negative prediction does not rule out diabetes.
- **Historical & Categorical Constraints:** Predictions reflect patterns learned from the training dataset only (for example, `smoking_history` includes a `"No Info"` category, and laboratory/lifestyle dynamics not captured by these eight attributes are unseen by the models).
- **Default Decision Threshold:** Class labels use each classifier's default threshold (`0.50` probability) and are not clinically calibrated for screening workflows.

### Medical Disclaimer
**This project is strictly for educational and demonstration purposes.** It is **not** a medical device, clinical decision support system, or diagnostic tool. Do not use predictions from this application to diagnose, treat, cure, or prevent any medical condition. Always consult a qualified healthcare professional for medical advice and diagnostic testing.
