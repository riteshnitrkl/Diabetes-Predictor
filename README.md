# Diabetes-Predictor

# Diabetes Prediction Using Machine Learning

## Project Overview

This project builds an end-to-end Machine Learning pipeline for predicting diabetes using patient health data.

The workflow covers complete data preprocessing, exploratory data analysis (EDA), feature engineering, feature selection, class imbalance handling, model training, hyperparameter tuning, and final model deployment preparation.

The objective is to identify individuals at risk of diabetes based on demographic, lifestyle, and clinical indicators.

---

## Dataset

Source: Kaggle Diabetes Prediction Dataset

Features:

- Gender
- Age
- Hypertension
- Heart Disease
- Smoking History
- BMI
- HbA1c Level
- Blood Glucose Level

Target Variable:

- Diabetes
  - 0 = Non-Diabetic
  - 1 = Diabetic

Dataset Size:

- 100,000 records
- 9 original features

---

## Project Structure

```text
Diabetes Prediction Model/
│
├── data/
│   └── diabetes.csv
│
├── outputs/
│
├── app/
│
├── ML_pipeline.ipynb
│
├── diabetes_xgboost_model.pkl
│
├── diabetes_scaler.pkl
│
├── requirements.txt
│
└── README.md
```

---

## Exploratory Data Analysis

The following analyses were performed:

### Target Variable Analysis

- Diabetes class distribution
- Count and percentage analysis

### Data Quality Checks

- Missing Value Analysis
- Duplicate Record Detection
- Data Type Validation

### Univariate Analysis

Continuous Variables:

- Histogram
- Density Plot (KDE)
- Boxplot

Categorical Variables:

- Count Plot
- Category Distribution Analysis

### Bivariate Analysis

Continuous Features vs Target:

- Boxplots
- Distribution Comparison

Categorical Features vs Target:

- Crosstab Analysis
- Diabetes Rate Comparison

### Outlier Analysis

- IQR Method
- Outlier Percentage Detection
- Winsorization (1st–99th Percentile Capping)

### Skewness Analysis

- Skewness Detection
- Automatic Transformation Selection

Methods Evaluated:

- Log Transformation
- Yeo-Johnson Transformation
- Box-Cox Transformation

---

## Feature Engineering

### One-Hot Encoding

Applied on:

- Gender
- Smoking History

### Correlation Analysis

- Correlation Matrix
- High Correlation Detection

### Information Value (IV)

IV Interpretation:

| IV Range | Interpretation |
|-----------|---------------|
| <0.02 | Not Useful |
| 0.02–0.1 | Weak |
| 0.1–0.3 | Medium |
| 0.3–0.5 | Strong |
| >0.5 | Suspicious |

### Variance Inflation Factor (VIF)

Used for multicollinearity detection and removal.

---

## Data Preprocessing

### Scaling

StandardScaler was applied to:

- Age
- BMI
- HbA1c Level
- Blood Glucose Level

### Train-Test Splits

Evaluated:

- 80-20 Split
- 70-30 Split

### Class Imbalance Handling

Techniques Used:

- SMOTE
- ADASYN

---

## Machine Learning Models

### Logistic Regression

Baseline linear model.

### Random Forest Classifier

Ensemble tree-based model.

### XGBoost Classifier

Gradient boosting model used as final production model.

---

## Hyperparameter Tuning

Technique:

- RandomizedSearchCV

Cross Validation:

- Stratified K-Fold (5 Folds)

Optimization Metric:

- Recall Score

---

## Evaluation Metrics

The following metrics were used:

- Accuracy
- Recall
- F1 Score
- ROC-AUC
- KS Statistic
- Decile Analysis

---

## Final Model

Selected Model:

XGBoost Classifier

Configuration:

- Train-Test Split: 70-30
- Sampling Method: SMOTE

Reason for Selection:

- Highest KS Statistic
- Strong Recall Performance
- Stable Generalization

---

## Model Export

The trained model and preprocessing objects are exported using Joblib.

```python
joblib.dump(final_xgb, "diabetes_xgboost_model.pkl")
joblib.dump(scaler, "diabetes_scaler.pkl")
```

Generated Files:

- diabetes_xgboost_model.pkl
- diabetes_scaler.pkl

---

## Installation

Clone Repository

```bash
git clone <repository-url>
cd Diabetes-Prediction-Model
```

Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Project

Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
ML_pipeline.ipynb
```

Execute all cells sequentially.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- XGBoost
- Imbalanced-Learn
- Statsmodels
- SciPy
- Joblib

---

## Future Improvements

- Streamlit Web Application
- Model Monitoring Dashboard
- SHAP Explainability
- Automated Retraining Pipeline
- Cloud Deployment (AWS/GCP/Azure)

---

## Author

Ritesh Kumar Chaurasiya

B.Tech Computer Science & Engineering

National Institute of Technology Rourkela
