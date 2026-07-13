# Fraud Detection Case Study

## Project overview

This project investigates fraudulent financial transactions using exploratory data analysis, feature engineering, class-imbalance techniques, and several machine-learning models. The complete workflow is contained in `Fraud_Detection_CaseStudy (2).ipynb`.

The main goal was not simply to maximize accuracy. Fraud cases represent a very small percentage of the data, so a model can achieve high accuracy while still missing many fraudulent transactions. For that reason, I compared models using fraud precision, recall, F1 score, ROC AUC, and PR AUC.

## What I did

### 1. Data loading and cleaning

I loaded the transaction data from `fraud.csv`, inspected its structure, checked data types and missing values, and cleaned quotation marks stored inside categorical values. I also removed `zipcodeOri` and `zipMerchant` because each contained only one unique value and therefore provided no useful predictive information.

### 2. Exploratory data analysis

I explored the data from several perspectives:

- Measured the target distribution and confirmed that fraud is highly imbalanced.
- Compared transaction amounts for legitimate and fraudulent activity.
- Used the interquartile range method to examine transaction-amount outliers and their fraud rate.
- Compared transaction volume and fraud rate across purchase categories.
- Studied fraud patterns by customer age group and gender.
- Examined how fraud changes over simulated time.
- Investigated merchant transaction concentration and merchant-level risk.
- Examined fraud activity by customer.
- Created a correlation heatmap for the numerical variables.

The analysis showed that fraud risk varies by transaction amount, category, customer characteristics, merchant, and simulated time. It also confirmed that accuracy alone would be misleading for model evaluation.

### 3. Feature engineering

I sorted transactions by simulated time and created additional behavioral and time-based features:

- `log_amount`: a logarithmic transformation of transaction amount to reduce the effect of very large values.
- `simulated_hour`: the simulated hour of the day derived from the transaction step.
- `customer_transaction_count`: the number of earlier transactions made by the same customer.
- `hours_since_last_transaction`: the time since the customer's previous transaction.

The final feature set included time, transaction behavior, age, gender, purchase category, and merchant.

### 4. Data preparation

I divided the data into stratified training and test sets using an 80/20 split. Stratification preserved the fraud rate in both sets.

For preprocessing, I used a `ColumnTransformer` that:

- Standardized numerical features with `StandardScaler`.
- Encoded categorical features with `OneHotEncoder`.
- Handled previously unseen categories during testing.

The preprocessing pipeline was fitted only on the training data to prevent information leakage.

### 5. Handling class imbalance

For each main model, I compared four training strategies:

1. Baseline training with the original class distribution.
2. Class weighting to assign greater importance to fraud cases.
3. SMOTE to generate synthetic minority-class observations.
4. Random undersampling to reduce the size of the majority class.

This comparison demonstrates the trade-off between catching more fraud and generating more false-positive alerts.

### 6. Models tested

I trained and evaluated:

- Logistic Regression
- CatBoost
- Random Forest
- XGBoost
- A multilayer perceptron neural network
- A deeper multilayer perceptron neural network

I also tested XGBoost without the merchant feature to measure how strongly merchant identity affected performance.

### 7. Model interpretation

I used several methods to understand the models rather than treating them as black boxes:

- Logistic Regression coefficients
- CatBoost, Random Forest, and XGBoost feature importance
- SHAP explanations for XGBoost
- SHAP explanations for the neural network
- Confusion matrices for the baseline models

I also performed a threshold sensitivity analysis for XGBoost. Lower thresholds increased fraud recall but reduced precision, while higher thresholds increased precision at the cost of missing more fraud.

## Main results

The baseline neural network produced the strongest overall balance in the final comparison, with an F1 score of `0.851`, ROC AUC of `0.999`, and PR AUC of `0.934`. Baseline CatBoost and XGBoost also performed strongly.

| Model | Training method | Precision | Recall | F1 | PR AUC |
|---|---|---:|---:|---:|---:|
| Neural Network | Baseline | 0.907 | 0.802 | 0.851 | 0.934 |
| CatBoost | Baseline | 0.910 | 0.790 | 0.846 | 0.917 |
| XGBoost | Baseline | 0.888 | 0.806 | 0.845 | 0.921 |
| Deep Neural Network | Baseline | 0.878 | 0.810 | 0.842 | 0.927 |
| Random Forest | Baseline | 0.921 | 0.706 | 0.800 | 0.906 |
| Logistic Regression | Baseline | 0.854 | 0.732 | 0.788 | 0.875 |

Class weighting and resampling generally increased fraud recall, often to approximately `0.99`, but substantially reduced precision. This means that these approaches caught more fraudulent transactions while incorrectly flagging many more legitimate transactions. The best approach therefore depends on the operational cost of missed fraud compared with the cost of investigating false alerts.

Removing the merchant feature reduced baseline XGBoost recall from `0.806` to `0.683` and PR AUC from `0.921` to `0.855`, showing that merchant information contributed meaningful predictive value.

## Repository contents

- `Fraud_Detection_CaseStudy (2).ipynb`: the complete analysis, modeling, evaluation, and interpretation workflow.
- `README.md`: project documentation.

The dataset is expected to be named `fraud.csv` and placed in the same directory as the notebook. It is not included here.

## How to run the project

1. Install Python 3 and Jupyter Notebook or JupyterLab.
2. Place `fraud.csv` in the project directory.
3. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn catboost xgboost shap jupyter
```

4. Open `Fraud_Detection_CaseStudy (2).ipynb`.
5. Run the cells from top to bottom.

## Tools and libraries

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- imbalanced-learn
- CatBoost
- XGBoost
- SHAP
- Jupyter Notebook

## Key takeaway

Fraud detection is an imbalanced classification problem where model selection must consider business costs. A useful model must balance the ability to detect fraud with the number of legitimate transactions incorrectly flagged. In this analysis, nonlinear models performed best overall, while class weighting and resampling provided alternative operating points when maximizing fraud recall was the main priority.
