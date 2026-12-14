
# AI-assisted (ChatGPT), checked by me

import json
import sys
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import prep


# --------------------------------------------------
# 1. FEATURE DEFINITIONS
# --------------------------------------------------

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# --------------------------------------------------
# 2. SPLIT DATA INTO TRAINING AND TESTING SETS
# --------------------------------------------------

def split_data(df, features=FEATURES):
    """Split data into 75% training and 25% testing."""

    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 3. BUILD PREPROCESSING AND MODEL PIPELINE
# --------------------------------------------------

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build a pipeline that preprocesses data and trains a model."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# --------------------------------------------------
# 4. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

def evaluate(pipe, X_test, y_test):
    """Calculate classification metrics and confusion matrix."""

    predictions = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, predictions, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }

    return results


# --------------------------------------------------
# 5. FAIRNESS REPORT BY GROUP
# --------------------------------------------------

def group_report(y_true, y_pred, groups):
    """Compare actual and predicted churn across groups."""

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, part in data.groupby("group", sort=True):
        actual_churners = part["actual"].sum()

        if actual_churners == 0:
            group_recall = 0.0
        else:
            group_recall = (
                ((part["actual"] == 1) &
                 (part["predicted"] == 1)).sum()
                / actual_churners
            )

        rows.append({
            "group": group,
            "customers": len(part),
            "actual_churn_pct": round(part["actual"].mean() * 100, 1),
            "predicted_churn_pct": round(
                part["predicted"].mean() * 100, 1
            ),
            "recall": round(group_recall, 3)
        })

    report = pd.DataFrame(rows).set_index("group")

    return report[
        [
            "customers",
            "actual_churn_pct",
            "predicted_churn_pct",
            "recall"
        ]
    ]


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    input_path = argv[0] if argv else "data/customers.csv"

    # Load and clean customer data.
    raw = prep.load_raw(input_path)
    df = prep.clean_customers(raw)

    # Split data.
    X_train, X_test, y_train, y_test = split_data(df)

    # Define the four required models.
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    all_results = {}
    fitted_models = {}

    # Train and evaluate all four models.
    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        all_results[name] = results
        fitted_models[name] = pipe

        print(
            f"{name}: "
            f"accuracy={results['accuracy']:.3f}, "
            f"precision={results['precision']:.3f}, "
            f"recall={results['recall']:.3f}, "
            f"f1={results['f1']:.3f}, "
            f"confusion={results['confusion']}"
        )

    # --------------------------------------------------
    # 7. FIVE-FOLD CROSS-VALIDATION
    # --------------------------------------------------

    cv_model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        cv_model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"logistic_balanced CV F1: "
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # --------------------------------------------------
    # 8. DATA LEAKAGE EXPERIMENT
    # --------------------------------------------------

    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        split_data(df, leakage_features)
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    leakage_results = evaluate(
        leakage_pipe,
        X_test_leak,
        y_test_leak
    )

    all_results["leakage"] = leakage_results

    print(
        f"leakage: "
        f"accuracy={leakage_results['accuracy']:.3f}, "
        f"precision={leakage_results['precision']:.3f}, "
        f"recall={leakage_results['recall']:.3f}, "
        f"f1={leakage_results['f1']:.3f}, "
        f"confusion={leakage_results['confusion']}"
    )

    # --------------------------------------------------
    # 9. FAIRNESS CHECK FOR BALANCED LOGISTIC MODEL
    # --------------------------------------------------

    balanced_model = fitted_models["logistic_balanced"]

    balanced_predictions = balanced_model.predict(X_test)

    fairness = group_report(
        y_test,
        balanced_predictions,
        df.loc[X_test.index, "area_type"]
    )

    print("\nFairness report by area type:")
    print(fairness.to_string())

    # --------------------------------------------------
    # 10. SAVE ALL FIVE MODEL RESULTS
    # --------------------------------------------------

    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nModel results saved to out/metrics.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
