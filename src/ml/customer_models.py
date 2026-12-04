
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "customers_clean.csv"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports" / "day2"
ARTIFACT_DIR = ROOT / "artifacts" / "ml"

for folder in [MODEL_DIR, REPORT_DIR, ARTIFACT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def load_customer_data():
    """Load cleaned customer data and prepare date features."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["signup_date", "last_purchase_date"],
    )

    if "churn" not in df.columns:
        raise ValueError("The customer dataset must contain a churn column.")

    df = df.dropna(subset=["churn"]).copy()
    df["churn"] = pd.to_numeric(df["churn"], errors="coerce")
    df = df.dropna(subset=["churn"])
    df["churn"] = df["churn"].astype(int)

    if "signup_date" in df.columns:
        reference_date = df["signup_date"].max()
        df["tenure_days"] = (
            reference_date - df["signup_date"]
        ).dt.days

    return df


def build_preprocessor(X):
    """Create numerical and categorical preprocessing."""

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if not transformers:
        raise ValueError("No usable input features were found.")

    preprocessor = ColumnTransformer(transformers=transformers)

    return preprocessor


def train_churn_models():
    print("\nCUSTOMER CHURN PREDICTION")
    print("=" * 55)

    df = load_customer_data()

    # Exclude identifiers, target, and potential target-leakage columns.
    excluded_columns = [
        "customer_id",
        "name",
        "churn",
        "days_inactive",
        "last_purchase_date",
        "signup_date",
    ]

    feature_columns = [
        column for column in df.columns
        if column not in excluded_columns
    ]

    X = df[feature_columns].copy()
    y = df["churn"]

    if y.nunique() < 2:
        raise ValueError(
            "Churn prediction requires at least two target classes."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "Each churn class needs at least two records for a stratified split."
        )

    print("Dataset rows:", len(df))
    print("Feature columns:", feature_columns)
    print("\nTarget distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

    except ImportError:
        print("XGBoost is unavailable. Skipping that model.")

    results = []
    trained_models = {}

    for model_name, estimator in models.items():
        print(f"\nTraining: {model_name}")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, zero_division=0)

        try:
            auc = roc_auc_score(y_test, probabilities)
        except ValueError:
            auc = None

        results.append({
            "model": model_name,
            "accuracy": float(accuracy),
            "f1_score": float(f1),
            "roc_auc": float(auc) if auc is not None else None,
        })

        trained_models[model_name] = pipeline

        print("Accuracy:", round(accuracy, 4))
        print("F1-score:", round(f1, 4))
        print("ROC-AUC:", round(auc, 4) if auc is not None else "N/A")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        matrix = confusion_matrix(y_test, predictions)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Not Churned", "Churned"],
        )

        display.plot()
        plt.title(f"Churn Confusion Matrix - {model_name}")
        plt.tight_layout()

        filename = (
            model_name.lower()
            .replace(" ", "_")
            + "_confusion_matrix.png"
        )

        plt.savefig(REPORT_DIR / filename, dpi=150)
        plt.close()

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False,
    )

    print("\nMODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORT_DIR / "churn_model_comparison.csv",
        index=False,
    )

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_churn_model.joblib",
    )

    metadata = {
        "best_model": best_model_name,
        "features": feature_columns,
        "target": "churn",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "selection_metric": "F1-score",
        "metrics": results,
    }

    with open(
        ARTIFACT_DIR / "churn_model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nBEST MODEL:", best_model_name)
    print("Saved model:", MODEL_DIR / "best_churn_model.joblib")
    print("Saved comparison:", REPORT_DIR / "churn_model_comparison.csv")
    print("Saved metadata:", ARTIFACT_DIR / "churn_model_metadata.json")
    print("\nChurn model training completed successfully.")


if __name__ == "__main__":
    train_churn_models()
