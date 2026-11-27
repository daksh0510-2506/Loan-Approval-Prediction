import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    ConfusionMatrixDisplay, RocCurveDisplay
)

import os

# 1. Create output folder
os.makedirs("outputs", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("loan_approval_prediction_dataset.csv")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# 3. Remove duplicate rows and rows without target
df = df.drop_duplicates()
df = df.dropna(subset=["Loan_Status"])

# 4. Prepare target variable
df["Loan_Status"] = (
    df["Loan_Status"].astype(str).str.strip().str.upper()
)

df = df[df["Loan_Status"].isin(["Y", "N"])].copy()

y = df["Loan_Status"].map({"N": 0, "Y": 1})

# 5. Separate features and target
X = df.drop(columns=["Loan_Status", "Loan_ID"], errors="ignore")

# Convert numeric-looking object columns when appropriate
for col in X.select_dtypes(include="object").columns:
    converted = pd.to_numeric(X[col], errors="coerce")
    if X[col].notna().sum() > 0:
        if converted.notna().sum() / X[col].notna().sum() >= 0.90:
            X[col] = converted

# 6. Exploratory Data Analysis

# Target distribution
print("\nLoan status counts:")
print(df["Loan_Status"].value_counts())

sns.countplot(data=df, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.tight_layout()
plt.savefig("outputs/target_distribution.png")
plt.show()

# Missing values chart
missing = df.isnull().sum()
missing = missing[missing > 0]

if len(missing) > 0:
    missing.plot(kind="bar")
    plt.title("Missing Values")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/missing_values.png")
    plt.show()

# Numeric feature distributions
X.select_dtypes(include=np.number).hist(
    figsize=(10, 7), bins=20
)
plt.suptitle("Numeric Feature Distributions")
plt.tight_layout()
plt.savefig("outputs/numeric_distributions.png")
plt.show()

# Property area comparison
if "Property_Area" in df.columns:
    sns.countplot(
        data=df, x="Property_Area", hue="Loan_Status"
    )
    plt.title("Loan Status by Property Area")
    plt.tight_layout()
    plt.savefig("outputs/status_by_property_area.png")
    plt.show()

# 7. Identify feature types
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
categorical_cols = [
    col for col in X.columns if col not in numeric_cols
]

# 8. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# 9. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 10. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
}

results = []

# 11. Train and evaluate
for name, classifier in models.items():

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n==========", name, "==========")

    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_test, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, predictions, zero_division=0), 4
    ))
    print("F1-score:", round(
        f1_score(y_test, predictions, zero_division=0), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Rejected", "Approved"],
        zero_division=0
    ))

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=["Rejected", "Approved"],
        cmap="Blues"
    )
    plt.title("Confusion Matrix - " + name)
    plt.tight_layout()
    plt.savefig(
        "outputs/confusion_matrix_"
        + name.lower().replace(" ", "_") + ".png"
    )
    plt.show()

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

# 12. Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "F1-score", ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv("outputs/model_comparison.csv", index=False)

# 13. ROC curve comparison
plt.figure(figsize=(7, 5))

for name, classifier in models.items():
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])
    model.fit(X_train, y_train)
    RocCurveDisplay.from_estimator(
        model, X_test, y_test, name=name, ax=plt.gca()
    )

plt.title("ROC Curve Comparison")
plt.tight_layout()
plt.savefig("outputs/roc_curve_comparison.png")
plt.show()

print("\nProject completed successfully!")
print("Check the outputs folder for charts and results.")
