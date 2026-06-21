# Customer Churn Intelligence

An end-to-end machine learning project that predicts customer churn using the Telco Customer Churn dataset.

## Problem Statement

Customer churn directly impacts business revenue. This project helps businesses identify customers who are likely to leave, enabling proactive retention strategies.

## Features

* Automated EDA using YData Profiling and Sweetviz
* Data preprocessing pipeline with ColumnTransformer
* Class imbalance handling using Logistic Regression with class weights
* Model comparison across multiple algorithms
* Threshold tuning for business optimization
* Model explainability using SHAP
* Interactive Streamlit application

## Dataset

* Records: 7,043 customers
* Features: 20
* Target Variable: Churn

## Project Structure

```text
customer-churn-intelligence/

├── app/
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
├── requirements.txt
└── README.md
```

## Model Performance

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 0.74  |
| Precision | 0.50  |
| Recall    | 0.78  |
| F1 Score  | 0.61  |
| ROC-AUC   | 0.84  |

Threshold selected: 0.55

## Business Insights

* Month-to-month contracts have higher churn rates.
* Customers with shorter tenure are more likely to churn.
* Customers without tech support or online security have higher churn risk.
* Higher monthly charges increase churn probability.

## Tech Stack

* Python
* Pandas
* Scikit-learn
* Streamlit
* SHAP
* YData Profiling
* Sweetviz

## Run Locally

```bash
git clone <repository-url>

cd customer-churn-intelligence

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

python src/train.py

python -m streamlit run app/app.py
```
