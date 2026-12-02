# Telco Customer Churn Prediction

Coursework for **CM2604 Machine Learning, Part 01**. The project predicts whether a telecom customer will leave (churn) using the IBM Telco Customer Churn dataset, and compares three classifiers (KNN, Logistic Regression and Random Forest) under default and tuned hyperparameters.

## Results

Test set: 1,409 customers (20% stratified hold-out, 374 churners). Metrics are for the churn class.

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Default | 0.763 | 0.554 | 0.551 | 0.552 | 0.792 |
| KNN | Tuned | 0.790 | 0.609 | 0.583 | 0.596 | 0.831 |
| Logistic Regression | Default | 0.806 | 0.658 | 0.556 | 0.603 | 0.842 |
| Logistic Regression | Tuned | 0.744 | 0.511 | 0.783 | 0.619 | 0.841 |
| Random Forest | Default | 0.796 | 0.647 | 0.505 | 0.568 | 0.826 |
| **Random Forest** | **Tuned** | 0.760 | 0.534 | 0.767 | **0.629** | **0.843** |

- The **tuned Random Forest** scores best on F1 and ROC-AUC, with tuned Logistic Regression very close behind.
- Tuning selected `class_weight="balanced"` for Logistic Regression and Random Forest. Recall rose from about 0.5 to about 0.77, at the cost of lower precision and accuracy. For churn this is usually the right trade, because a missed churner costs more than an unneeded retention offer.
- The main churn drivers are short tenure, month-to-month contracts, fibre-optic internet and electronic-check payment.

The full discussion is in section 6 of `notebooks/models_tuning_evaluation.ipynb`. The numbers above are saved in `results/model_comparison.csv`.

## Data

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`: the IBM Telco Customer Churn sample dataset (7,043 customers, 21 columns), covering account details (tenure, contract, payment method, charges), subscribed services and demographics. The target is `Churn` (Yes/No). About 26.5% of customers churned, so the classes are imbalanced.

## Pipeline

1. **Cleaning** (`src/preprocessing.py`, `load_and_clean`)
   - Drop `customerID`.
   - Convert `TotalCharges` to numeric. Its 11 blank values all belong to customers with `tenure = 0`, so they are set to 0.
   - Recode "No internet service" and "No phone service" to "No", since that information is already in `InternetService` and `PhoneService`.
   - Treat `SeniorCitizen` as a category and map `Churn` to 1/0.
2. **Split** (`split_data`): stratified 80/20 train/test split, `random_state=42`.
3. **Encoding and scaling** (`build_preprocessor`): `StandardScaler` on `tenure`, `MonthlyCharges` and `TotalCharges`; `OneHotEncoder(drop="first")` on the categorical columns.
4. **Models**: each model sits in a scikit-learn `Pipeline` with the preprocessor, so scaling and encoding are re-fitted inside every cross-validation fold and no test data leaks into training.
5. **Setting 1, defaults**: scikit-learn default hyperparameters, checked with 5-fold stratified cross-validation.
6. **Setting 2, tuned**: hyperparameters chosen by 5-fold cross-validation on the training set, optimising churn-class F1. Grid search for KNN and Logistic Regression, randomised search (30 samples) for Random Forest. `class_weight` is part of the search rather than assumed.
7. **Evaluation** (`src/evaluation.py`): accuracy, precision, recall, F1 and ROC-AUC on the untouched test set, plus confusion matrices, ROC curves and feature importances.

## Notebooks (run in this order)

Run the notebooks from inside `notebooks/`, because they use relative paths (`../data`, `../src`, `../results`, `../figures`).

| # | Notebook | What it does | Outputs |
|---|---|---|---|
| 1 | `churn_analysis.ipynb` | Exploratory data analysis: data quality, class balance, numeric and categorical features vs churn, correlations | `figures/01`–`07` |
| 2 | `preprocessing.ipynb` | Runs and explains the cleaning, split and encoding steps from `src/preprocessing.py` | none (checks only) |
| 3 | `models_baseline.ipynb` | Setting 1: the three models with default hyperparameters | `results/baseline_results.csv` |
| 4 | `models_tuning_evaluation.ipynb` | Setting 2: tuning, default vs tuned comparison, confusion matrices, ROC curves, feature drivers and discussion | `results/model_comparison.csv`, `figures/08`–`11` |

Notebook 4 reads `results/baseline_results.csv`, so run notebook 3 first.

## Repository layout

```
data/       raw dataset
notebooks/  analysis and modelling notebooks (run in the order above)
src/        shared preprocessing and evaluation code
results/    metric tables (CSV)
figures/    saved plots
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

The notebooks were last run with Python 3.13, scikit-learn 1.9 and pandas 3.1. scikit-learn 1.8 or newer is required: the Logistic Regression search switches between L1 and L2 with `l1_ratio`, which older versions ignore unless `penalty="elasticnet"`.

## Limitations

- All models use the default 0.5 probability threshold; threshold tuning was not explored.
- Results come from a single train/test split, and no significance test was run between Random Forest and Logistic Regression.
- The Random Forest search sampled 30 of 270 combinations, so a better configuration may exist.
