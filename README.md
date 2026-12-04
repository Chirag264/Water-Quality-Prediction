<div align="center">

# 💧 Water Quality Prediction and Analysis Using Machine Learning

**VOIS AICTE Batch 2 (2026–2027)**

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://water-quality-predictions.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.14.6-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Water--Quality--Prediction-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Chirag264/Water-Quality-Prediction)

### 🚀 Try the Live Interactive Web App
👉 **[Open Water Quality Prediction & Analysis Dashboard](https://water-quality-predictions.streamlit.app/)**

</div>

---

## 📑 Quick Navigation
- [Project Introduction & Problem Statement](#-project-introduction--problem-statement)
- [Interactive Streamlit App Features](#-interactive-streamlit-app-features)
- [Dataset Overview](#-dataset-overview)
- [Machine Learning Workflow & Models](#-machine-learning-workflow--models)
- [Actual Evaluation Results](#-actual-evaluation-results)
- [Project Structure](#-project-structure)
- [Installation & Local Setup](#-installation--local-setup)
- [Limitations & Safety Disclaimer](#-limitations--safety-disclaimer)

---

## 🎯 Project Introduction & Problem Statement

Access to safe drinking water is vital for public health. Water potability depends on multiple chemical and physical measurements interacting together, and raw datasets often contain **missing values** (`ph`, `Sulfate`, `Trihalomethanes`) and **uneven target classes** (`60.99%` Non-potable vs `39.01%` Potable).

This project builds a beginner-friendly, leak-free Machine Learning classification system in **Python** and **Scikit-learn** to predict whether a water sample is **Potable (`1`)** or **Non-potable (`0`)**, deployed as an interactive **Streamlit** dashboard at **[water-quality-predictions.streamlit.app](https://water-quality-predictions.streamlit.app/)**.

---

## 🖥️ Interactive Streamlit App Features

The web application (`app.py`) uses a clean blue-and-white theme across five interactive pages:

| Page | Interactive Capabilities |
| :--- | :--- |
| **1. Home / Dashboard** | Live dataset metric cards computed directly from `water_potability.csv`, class balance chart, and saved model summary (`0.50` default & `0.40` CV-selected threshold). |
| **2. Water Quality Prediction** | One-click demo presets (`Load Sample Potable Case`, `Load Sample Non-potable Case`, `Reset to Dataset Medians`), 9 numeric inputs with CSV range tooltips, automatic median imputation when fields are left blank, decision threshold selector (`0.50` vs `0.40`), `classes_`-matched probability bars, median comparison bar chart, and **Download Prediction Report (CSV)**. |
| **3. Dataset Analysis** | Organized into tabs (**Data Explorer**, **Feature Distributions**, **Correlations & Missing Data**) with Potability filtering, `.describe()` toggle, Histogram + Boxplot / KDE overlap switch, and selectable heatmap color themes. |
| **4. Model Performance** | 6-model CV comparison table & metric sorter, primary vs CV-selected threshold confusion matrices, expandable classification reports, and toggleable Feature Importance vs Permutation Importance (Test-Set Diagnostic). |
| **5. About Project** | Expandable problem statement, live CSV feature reference table with dynamic missing counts/medians, tested environment info, and viva quick notes. |

---

## 🧪 Dataset Overview

The dataset (`water_potability.csv`) contains **3,276 samples** (`0` duplicate rows) and **10 columns** (`9` numeric input features + `1` binary target `Potability`):

<details>
<summary><strong>Click to expand all 10 dataset columns & missing-value counts</strong></summary>

| Column | Description | Missing Values | Role |
| :--- | :--- | :---: | :--- |
| `ph` | Acidity or alkalinity level (`0–14`) | 491 | Input Feature |
| `Hardness` | Capacity to precipitate soap (`mg/L`) | 0 | Input Feature |
| `Solids` | Total dissolved solids (`ppm`) | 0 | Input Feature |
| `Chloramines` | Disinfectant chloramines (`ppm`) | 0 | Input Feature |
| `Sulfate` | Dissolved sulfates (`mg/L`) | 781 | Input Feature |
| `Conductivity` | Electrical conductivity (`uS/cm`) | 0 | Input Feature |
| `Organic_carbon` | Total organic carbon (`ppm`) | 0 | Input Feature |
| `Trihalomethanes` | Disinfection byproduct (`ug/L`) | 162 | Input Feature |
| `Turbidity` | Suspended solids light scattering (`NTU`) | 0 | Input Feature |
| `Potability` | `0` = Non-potable (`1,998` / `60.99%`), `1` = Potable (`1,278` / `39.01%`) | 0 | Target Label |

</details>

Missing values are handled strictly inside each model's Scikit-learn `Pipeline` using `SimpleImputer(strategy="median")` fitted only on training folds to prevent data leakage.

---

## ⚙️ Machine Learning Workflow & Models

1. **Stratified Split:** `80%` training (`2,620` rows) / `20%` untouched testing (`656` rows) with `stratify=y` and `random_state=42`.
2. **Leak-Free Pipelines:** `SimpleImputer(strategy="median")` for all models, plus `StandardScaler()` for Logistic Regression.
3. **6 Models Compared (5-Fold Stratified CV on `X_train` Only):**

| Model Name | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** (`class_weight="balanced"`) | 0.6691 | 0.5909 | 0.4950 | **0.5377** | **0.6935** |
| **HistGradientBoosting** (`class_weight="balanced"`) | 0.6347 | 0.5339 | **0.5068** | 0.5186 | 0.6756 |
| Decision Tree (`class_weight="balanced"`) | 0.5962 | 0.4828 | 0.4931 | 0.4879 | 0.5776 |
| Logistic Regression (`StandardScaler` + `balanced`) | 0.4947 | 0.3783 | 0.4619 | 0.4155 | 0.4768 |
| Extra Trees (`class_weight="balanced"`) | 0.6775 | 0.7034 | 0.2955 | 0.4148 | 0.6935 |
| Gradient Boosting | 0.6427 | 0.5988 | 0.2563 | 0.3575 | 0.6408 |

4. **Hyperparameter Tuning & Threshold Selection (`X_train` Only):**
   - `GridSearchCV` on **Random Forest** improved 5-fold CV F1-Score from `0.5377` to **`0.5566`**.
   - Out-of-fold CV probability thresholding (`cross_val_predict` on `X_train` only) selected `0.40` (CV F1 **`0.5872`**, CV Recall **`79.26%`**, CV Precision `46.63%`) as an alternative recall-oriented threshold alongside the `0.50` default.

---

## 📊 Actual Evaluation Results

Evaluated once on the **untouched test set (`X_test`, `656` samples)**:

| Configuration | Accuracy | Precision | Recall (Potable = 1) | F1-Score | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary Random Forest (`Threshold = 0.50`)** | **64.63%** | **55.66%** | 46.09% | 50.43% | **66.09%** | `[[306, 94], [138, 118]]` |
| **CV-Selected Threshold (`Threshold = 0.40`)** | 56.10% | 46.24% | **76.95%** | **57.77%** | 66.09% | `[[171, 229], [59, 197]]` |

<details>
<summary><strong>Click to read Confusion Matrix & Recall Trade-off Explanation</strong></summary>

- **Confusion Matrix (`Threshold = 0.50`):**
  - `TN = 306`: Non-potable samples correctly predicted `0`.
  - `FP = 94`: Non-potable samples wrongly predicted `1` (Potable).
  - `FN = 138`: Potable samples missed (predicted `0`).
  - `TP = 118`: Potable samples correctly predicted `1`.
- **Why Potable Recall is Low at `0.50`:** Class imbalance (`60.99%` vs `39.01%`) and heavy feature overlap between potable and non-potable water push many borderline potable probabilities slightly below `0.50` (`0.40–0.49`).
- **Threshold Trade-off (`0.50` vs `0.40`):** Lowering the threshold to `0.40` raises Potable Recall (`46.09% -> 76.95%`) and F1-Score (`50.43% -> 57.77%`), **but** increases False Positives (`94 -> 229`) and lowers Precision (`55.66% -> 46.24%`) and Accuracy (`64.63% -> 56.10%`). Higher recall does **not** mean safer water.

</details>

---

## 📁 Project Structure

```text
Water_Quality_Prediction/
│
├── water_potability.csv           # Original dataset (3,276 rows, 10 columns)
├── Water_Quality_Prediction.ipynb # Complete 25-section ML notebook (with viva notes)
├── app.py                         # Interactive 5-page Streamlit web application
├── best_water_quality_model.pkl   # Saved pipeline + portable list/dict metadata
├── requirements.txt               # Tested compatible library versions
└── README.md                      # Project documentation
```

---

## 🛠️ Installation & Local Setup

<details>
<summary><strong>Tested Environment Versions (Python 3.14.6)</strong></summary>

- `pandas==3.0.5`
- `numpy==2.4.6`
- `matplotlib==3.11.1`
- `seaborn==0.13.2`
- `scikit-learn==1.9.0`
- `streamlit==1.60.0`
- `joblib==1.5.3`
- `pyarrow==24.0.0` (required by `streamlit 1.60.0`; `best_water_quality_model.pkl` stores plain lists/dicts and loads without `pyarrow`)

</details>

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Chirag264/Water-Quality-Prediction.git
cd Water-Quality-Prediction
pip install -r requirements.txt
```

### 2. Run the Notebook (Model Generation & Verification)
1. Open `Water_Quality_Prediction.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run all cells sequentially from top to bottom to train, evaluate, and save `best_water_quality_model.pkl`.

### 3. Launch Streamlit Locally
```bash
streamlit run app.py
```
Or visit the hosted live app directly: **[https://water-quality-predictions.streamlit.app/](https://water-quality-predictions.streamlit.app/)**

---

## ⚠️ Limitations & Safety Disclaimer

> **Educational Screening Only:** This project is an academic Machine Learning screening tool based solely on statistical patterns in `water_potability.csv`.
> - Chemical features overlap heavily between potable and non-potable samples, limiting accuracy and recall.
> - Missing entries in `ph`, `Sulfate`, and `Trihalomethanes` are estimated via median imputation.
> - Critical biological and toxic indicators (bacteria/*E. coli*, viruses, lead, arsenic, pesticides) are **not** present in this dataset.
> - **Model predictions are NOT proof of safe drinking water.** Always rely on certified laboratory testing before declaring water safe to drink.
