# Customer Churn Prediction

## Project Overview
Built a machine learning model to predict telecom customer churn using customer demographic, contract, and billing data.

## Tools Used
- Python
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn

## Models Implemented
- Logistic Regression
- Random Forest Classifier

## How to run
1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle "Telco Customer Churn" dataset and put it next to the notebook.
2. `pip install -r requirements.txt`
3. Open `customer_churn_prediction.ipynb` and run all cells.

Or, without Jupyter, train all three models and print their scores:

```
python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv
python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv --cv 5   # adds 5-fold cross-validation
```

## Results
7,043 customers (7,032 after dropping rows with missing TotalCharges), 26.6% churn. 80/20 split, `random_state=42`, 1,407 test customers.

| Model | Accuracy | Churn recall | Churn precision | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.79 | 0.51 | 0.62 | 0.83 |
| Random Forest | 0.79 | 0.49 | 0.65 | 0.83 |
| Random Forest, class-weighted | 0.75 | 0.74 | 0.51 | 0.83 |

The class-weighted Random Forest catches far more churners (74% vs 49%) at the cost of more false alarms, which is usually the better trade for a retention team. ROC-AUC is about the same for all three models, so class weighting mostly moves the decision threshold rather than ranking customers better.

### Cross-validation
One split can be lucky or unlucky, so `python train.py <csv> --cv 5` also runs stratified 5-fold cross-validation (`shuffle=True`, `random_state=42`) on all 7,032 customers. Mean ± std across the 5 folds:

| Model | Accuracy | Churn recall | Churn precision | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.805 ± 0.005 | 0.546 ± 0.008 | 0.661 ± 0.014 | 0.844 ± 0.002 |
| Random Forest | 0.805 ± 0.008 | 0.515 ± 0.011 | 0.676 ± 0.021 | 0.843 ± 0.004 |
| Random Forest, class-weighted | 0.764 ± 0.007 | 0.765 ± 0.011 | 0.539 ± 0.010 | 0.845 ± 0.005 |

The CV scores are a little higher than the single-split table, so that test split is slightly harder than average. The ranking of the models and the recall vs precision trade-off stay the same, and the small standard deviations show the conclusions do not depend on the split.

### Choosing the decision threshold
Every model flags a customer as churn when its predicted probability is at least 0.5. A retention team may instead want a fixed recall, for example "catch at least 75% of churners". `python train.py <csv> --target-recall 0.75` picks, for each model, the highest threshold that still reaches that recall.

The threshold is chosen only from out-of-fold predictions on the 5,625 training customers (stratified 5-fold, `random_state=42`). The 1,407 test customers are never used to choose it. Scores on the same test split as the first table:

| Model | Threshold | Accuracy | Churn recall | Churn precision |
|---|---|---|---|---|
| Logistic Regression | 0.307 | 0.758 | 0.746 | 0.532 |
| Random Forest | 0.315 | 0.750 | 0.735 | 0.521 |
| Random Forest, class-weighted | 0.511 | 0.746 | 0.722 | 0.515 |

Plain Logistic Regression with a lower threshold now does as well as the class-weighted Random Forest (recall 0.746 vs 0.735 at 0.5). This supports the point above: class weighting mostly moves the threshold. Moving the threshold directly is simpler and lets the team pick the recall they need.

## Tests
The cleaning steps from the notebook also live in `churn_data.py` (`clean`, `build_features`, `load`), so they can be tested without the Kaggle file. The tests use a small made-up sample.

```
pip install pandas scikit-learn pytest
pytest -q
```

GitHub Actions runs the same tests on every push (`.github/workflows/tests.yml`).

## Key Insights
- Month-to-month customers churn more frequently
- Long-term contracts reduce churn
- Fiber optic users churned more: 41.9% vs 19.0% for DSL and 7.4% with no internet service

## Future Improvements
- XGBoost
- Hyperparameter tuning
- Deployment using Streamlit
