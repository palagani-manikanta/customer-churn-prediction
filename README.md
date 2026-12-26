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
```

## Results
7,043 customers (7,032 after dropping rows with missing TotalCharges), 26.6% churn. 80/20 split, `random_state=42`, 1,407 test customers.

| Model | Accuracy | Churn recall | Churn precision | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.79 | 0.51 | 0.62 | 0.83 |
| Random Forest | 0.79 | 0.49 | 0.65 | 0.83 |
| Random Forest, class-weighted | 0.75 | 0.74 | 0.51 | 0.83 |

The class-weighted Random Forest catches far more churners (74% vs 49%) at the cost of more false alarms, which is usually the better trade for a retention team. ROC-AUC is about the same for all three models, so class weighting mostly moves the decision threshold rather than ranking customers better.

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
