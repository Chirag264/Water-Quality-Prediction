# Water Quality Prediction and Analysis Using Machine Learning

**Project Context:** VOIS AICTE Batch 2 (2026–2027) — College Major Project

## Project Introduction
Access to safe drinking water is vital for public health. This project builds a beginner-friendly, leak-free Machine Learning classification system that analyzes chemical and physical water measurements and predicts whether a water sample is **Potable (`1`)** or **Non-potable (`0`)**, paired with an interactive **Streamlit** web application.

## Problem Statement
Water quality depends on multiple chemical and physical measurements interacting together. Raw datasets often contain missing values (`ph`, `Sulfate`, `Trihalomethanes`) and uneven target classes (`60.99%` Non-potable vs `39.01%` Potable), making manual inspection unreliable. This project prepares the data inside Scikit-learn `Pipeline` objects, compares six classification models using 5-fold Stratified Cross-Validation, tunes the winning model with `GridSearchCV`, optimizes the decision threshold strictly on training cross-validation folds, and deploys the model in a clean web dashboard.

## Dataset
The dataset (`water_potability.csv`) contains **3,276 samples** and **10 columns**:
- **Input Features (9):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Target Label (1):** `Potability` (`0 = Non-potable`, `1 = Potable`)

Missing values occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162), and are handled cleanly inside the Scikit-learn `Pipeline` using `SimpleImputer(strategy="median")` fitted only on training data to avoid data leakage.

## Project Structure
```
Water_Quality_Prediction/
│
├── water_potability.csv
├── Water_Quality_Prediction.ipynb
├── app.py
├── best_water_quality_model.pkl
├── requirements.txt
└── README.md
```

## Key Features
- Complete 25-section Jupyter Notebook written in simple, readable Python with Viva explanations before major sections.
- Portable `best_water_quality_model.pkl` bundle storing plain Python lists/dictionaries alongside the trained Scikit-learn `Pipeline` (preventing Pandas 3.0 `pyarrow` DataFrame serialization errors when loading the model).
- Interactive Streamlit web application (`app.py`) with 5 pages:
  - **Home / Dashboard:** Live dataset statistics calculated from CSV and saved model metrics.
  - **Water Quality Prediction:** Sample presets, custom numeric inputs, choice of decision threshold (`0.50` default vs `0.40` CV-selected), automatic median imputation for empty fields, `classes_`-matched probability bars, median comparison chart, and downloadable CSV report.
  - **Dataset Analysis:** Potability filter, statistical summary toggle, feature distribution / KDE overlay charts, missing-value breakdown, and correlation heatmap.
  - **Model Performance:** 6-model CV comparison, primary vs CV-selected threshold confusion matrices and classification reports, and feature/permutation importance.
  - **About Project:** Problem statement, live CSV feature table, environment info, and limitations.

## Machine Learning Models Compared (5-Fold Stratified CV on `X_train` Only)
| Model Name | CV Accuracy | CV Precision | CV Recall | CV F1-Score | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.6691 | 0.5909 | 0.4950 | **0.5377** | **0.6935** |
| **HistGradientBoosting** | 0.6347 | 0.5339 | **0.5068** | 0.5186 | 0.6756 |
| Decision Tree | 0.5962 | 0.4828 | 0.4931 | 0.4879 | 0.5776 |
| Logistic Regression | 0.4947 | 0.3783 | 0.4619 | 0.4155 | 0.4768 |
| Extra Trees | 0.6775 | 0.7034 | 0.2955 | 0.4148 | 0.6935 |
| Gradient Boosting | 0.6427 | 0.5988 | 0.2563 | 0.3575 | 0.6408 |

## Actual Final Test Set Results (Untouched `X_test`)
**Selected Model:** Tuned Random Forest (`GridSearchCV` on `X_train` optimizing F1-Score -> CV F1 improved from `0.5377` to **`0.5566`**)

- **Primary Configuration (Default Threshold = `0.50`):**
  - **Accuracy:** `64.63%` (`0.6463`)
  - **Precision:** `55.66%` (`0.5566`)
  - **Recall (Potable = 1):** `46.09%` (`0.4609`)
  - **F1-Score:** `50.43%` (`0.5043`)
  - **ROC-AUC:** `66.09%` (`0.6609`)
  - **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[306, 94], [138, 118]]`
    - `TN = 306`: Non-potable samples correctly identified as Non-potable (`0`).
    - `FP = 94`: Non-potable samples wrongly predicted as Potable (`1`).
    - `FN = 138`: Potable samples missed (predicted as `0`).
    - `TP = 118`: Potable samples correctly identified as Potable (`1`).

- **Threshold Optimization (Selected Strictly via `X_train` Out-of-Fold CV):**
  - Out-of-fold CV on `X_train` selected `0.40` (CV F1 `0.5872`, CV Recall `79.26%`, CV Precision `46.63%`).
  - Evaluated once on untouched `X_test` at threshold **`0.40`**:
    - **Accuracy:** `56.10%` (`0.5610`) | **Precision:** `46.24%` (`0.4624`) | **Recall:** **`76.95%`** (`0.7695`) | **F1-Score:** **`57.77%`** (`0.5777`)
    - **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[171, 229], [59, 197]]`
  - **Trade-off Explanation:** Lowering the threshold from `0.50` to `0.40` catches more potable samples (`TP: 118 -> 197`, `FN: 138 -> 59`), **but** increases False Positives (`FP: 94 -> 229`), wrongly labeling more non-potable samples as potable. Higher recall does **not** mean safer water!

## Tested Environment & Package Versions
This project and `best_water_quality_model.pkl` were generated and verified in:
- **Python:** `3.14.6`
- **pandas:** `3.0.5`
- **numpy:** `2.4.6`
- **matplotlib:** `3.11.1`
- **seaborn:** `0.13.2`
- **scikit-learn:** `1.9.0`
- **streamlit:** `1.60.0`
- **joblib:** `1.5.3`
- **pyarrow:** `24.0.0` (required by `streamlit 1.60.0`)

## Installation
1. Open the project folder (`Water_Quality_Prediction` / `Water Quality Prediction and Analysis`).
2. Install the tested library versions:
   ```bash
   pip install -r requirements.txt
   ```

## Model Generation & Loading Instructions
1. Open `Water_Quality_Prediction.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run all cells sequentially from top to bottom.
3. This trains the models, optimizes the threshold on `X_train` CV, evaluates once on `X_test`, and saves `best_water_quality_model.pkl` as a portable dictionary (`model_bundle`).
4. Verify loading in Python:
   ```python
   import joblib
   bundle = joblib.load("best_water_quality_model.pkl")
   model = bundle["model"]
   ```

## How to Launch Streamlit
Run the following command in the project folder:
```bash
streamlit run app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser.

## Project Limitations & Safety Disclaimer
- Features in the dataset show overlapping distributions between potable and non-potable samples, limiting achievable accuracy and recall.
- Important microbiological and toxic indicators (such as bacteria/*E. coli*, viruses, lead, arsenic, and pesticides) are not present in this dataset.
- **Educational Screening Only:** Predictions reflect statistical patterns in `water_potability.csv` and are **NOT** proof of real-world drinking water safety. Always rely on certified laboratory testing before declaring water safe to drink.
