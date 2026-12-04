
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "customers_clean.csv"
MODEL_DIR = ROOT / "models" / "regression"
REPORT_DIR = ROOT / "reports" / "day2"
ARTIFACT_DIR = ROOT / "artifacts" / "ml"

for folder in [MODEL_DIR, REPORT_DIR, ARTIFACT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def train_spending_models():
    print("\nCUSTOMER SPENDING PREDICTION")
    print("=" * 55)

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["signup_date", "last_purchase_date"],
    )

    target = "monthly_spend"

    if target not in df.columns:
        raise ValueError(f"Missing target column: {target}")

    # Exclude identifiers, dates and potential leakage columns.
    excluded = [
        "customer_id",
        "name",
        "monthly_spend",
        "churn",
        "days_inactive",
        "last_purchase_date",
    ]

    # signup_date is converted into a numerical tenure feature.
    if "signup_date" in df.columns:
        reference_date = df["signup_date"].max()
        df["tenure_days"] = (
            reference_date - df["signup_date"]
        ).dt.days

    feature_columns = [
        col for col in df.columns if col not in excluded
    ]

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[target], errors="coerce")

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    transformers = []

    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ))

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.01, max_iter=10000),
    }

    results = []
    trained_models = {}

    for name, estimator in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": float(mae),
            "MSE": float(mse),
            "RMSE": float(rmse),
            "R2": float(r2),
        })

        trained_models[name] = pipeline

        print("MAE:", round(mae, 4))
        print("MSE:", round(mse, 4))
        print("RMSE:", round(rmse, 4))
        print("R2:", round(r2, 4))

    results_df = pd.DataFrame(results).sort_values(
        by="RMSE",
        ascending=True,
    )

    print("\nREGRESSION MODEL COMPARISON")
    print("=" * 55)
    print(results_df.to_string(index=False))

    results_df.to_csv(
        REPORT_DIR / "spending_model_comparison.csv",
        index=False,
    )

    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_spending_model.joblib",
    )

    # Actual versus predicted visualization.
    best_predictions = best_model.predict(X_test)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.6)

    lower = min(y_test.min(), best_predictions.min())
    upper = max(y_test.max(), best_predictions.max())

    plt.plot([lower, upper], [lower, upper], linestyle="--")

    plt.xlabel("Actual Monthly Spending")
    plt.ylabel("Predicted Monthly Spending")
    plt.title(f"Actual vs Predicted - {best_name}")
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "spending_actual_vs_predicted.png",
        dpi=150,
    )
    plt.close()

    metadata = {
        "best_model": best_name,
        "target": target,
        "features": feature_columns,
        "selection_metric": "RMSE",
        "metrics": results,
    }

    with open(
        ARTIFACT_DIR / "spending_model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nBEST MODEL:", best_name)
    print("Model saved:", MODEL_DIR / "best_spending_model.joblib")
    print("Comparison saved:", REPORT_DIR / "spending_model_comparison.csv")
    print("\nSpending prediction training completed successfully.")


if __name__ == "__main__":
    train_spending_models()
