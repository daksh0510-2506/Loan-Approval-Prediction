
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1. Load dataset
df = pd.read_csv("loan_approval_prediction_dataset.csv")

# 2. Clean dataset
df = df.drop_duplicates()
df = df.dropna(subset=["Loan_Status"])

df["Loan_Status"] = (
    df["Loan_Status"].astype(str).str.strip().str.upper()
)

df = df[df["Loan_Status"].isin(["Y", "N"])].copy()

y = df["Loan_Status"].map({"N": 0, "Y": 1})

# 3. Separate features and target
X = df.drop(columns=["Loan_Status", "Loan_ID"], errors="ignore")

# Convert numeric-looking columns
for col in X.select_dtypes(include="object").columns:
    converted = pd.to_numeric(X[col], errors="coerce")

    if X[col].notna().sum() > 0:
        ratio = converted.notna().sum() / X[col].notna().sum()

        if ratio >= 0.90:
            X[col] = converted

# 4. Identify feature types
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()

categorical_cols = [
    col for col in X.columns if col not in numeric_cols
]

# 5. Preprocessing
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

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Train the models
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

trained_models = {}

for name, classifier in models.items():
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)
    trained_models[name] = model

# 8. Select model based on test F1-score
from sklearn.metrics import f1_score

scores = {}

for name, model in trained_models.items():
    predictions = model.predict(X_test)
    scores[name] = f1_score(
        y_test, predictions, zero_division=0
    )

best_name = max(scores, key=scores.get)
best_model = trained_models[best_name]

print("Selected model:", best_name)
print("Test F1-score:", round(scores[best_name], 4))

# 9. Enter applicant details
print("\n===== LOAN APPROVAL PREDICTION =====")
print("Enter details in the same format as the dataset.")
print("Press Enter to use the median/mode for missing values.\n")

applicant = {}

for col in X.columns:
    value = input(f"{col}: ").strip()

    if value == "":
        applicant[col] = np.nan

    elif col in numeric_cols:
        try:
            applicant[col] = float(value)
        except ValueError:
            print("Please enter a valid number for", col)
            raise SystemExit

    else:
        applicant[col] = value

# 10. Predict
new_data = pd.DataFrame([applicant], columns=X.columns)

prediction = int(best_model.predict(new_data)[0])

probabilities = best_model.predict_proba(new_data)[0]
classes = list(best_model.named_steps["classifier"].classes_)

approval_probability = probabilities[classes.index(1)]

print("\n===== PREDICTION RESULT =====")

if prediction == 1:
    print("Predicted Loan Status: APPROVED")
else:
    print("Predicted Loan Status: REJECTED")

print(
    "Estimated approval probability:",
    round(approval_probability * 100, 2), "%"
)

print("\nNote: This is an educational prediction,")
print("not a guarantee of actual loan approval.")
