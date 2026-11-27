# Loan Approval Prediction

A machine-learning project that predicts loan approval using applicant information. It compares Logistic Regression and Random Forest classifiers, evaluates their performance, and uses the model with the better test F1-score for an interactive prediction.

## Files
- `main.py` — exploratory analysis, preprocessing, training, evaluation, charts, and model comparison.
- `predict.py` — trains/selects a model and prompts for applicant details to predict approval.
- `loan_approval_prediction.ipynb` — notebook version of the project.
- `loan_approval_prediction_dataset.csv` — dataset used by the scripts.
- `requirements.txt` — Python dependencies.
- `outputs/` — charts and model comparison generated when `main.py` is run.

## Requirements
Python 3.9+ (recommended) and packages listed in `requirements.txt`.

Install packages:
```bash
pip install -r requirements.txt
```

## Run
Keep the CSV in the project root, then:
```bash
python main.py
```

For interactive prediction:
```bash
python predict.py
```

## Models and evaluation
- Logistic Regression
- Random Forest
- Preprocessing: median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features.
- Metrics: accuracy, precision, recall, F1-score, ROC-AUC, classification report, confusion matrix, and ROC curves.

This is an educational project; predictions are not a guarantee of actual loan approval.
