
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "customers_clean.csv"
MODEL_DIR = ROOT / "models" / "clustering"
REPORT_DIR = ROOT / "reports" / "day2"
ARTIFACT_DIR = ROOT / "artifacts" / "ml"

for folder in [MODEL_DIR, REPORT_DIR, ARTIFACT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def prepare_customer_features():
    """Load customers and prepare numerical clustering features."""

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["signup_date", "last_purchase_date"],
    )

    if "signup_date" in df.columns:
        reference_date = df["signup_date"].max()
        df["tenure_days"] = (
            reference_date - df["signup_date"]
        ).dt.days

    # Use customer behaviour and demographic features.
    feature_columns = [
        "age",
        "monthly_spend",
        "days_inactive",
        "tenure_days",
    ]

    missing = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Remove rows where every clustering feature is missing.
    valid_rows = X.notna().any(axis=1)
    df = df.loc[valid_rows].copy()
    X = X.loc[valid_rows].copy()

    if len(X) < 3:
        raise ValueError("At least three usable customers are required.")

    return df, X, feature_columns


def train_customer_segmentation():
    print("\nCUSTOMER SEGMENTATION USING K-MEANS")
    print("=" * 55)

    df, X, feature_columns = prepare_customer_features()

    print("Customers:", len(df))
    print("Features:", feature_columns)

    # Imputation and scaling are fitted together.
    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    X_scaled = preprocessing.fit_transform(X)

    max_k = min(8, len(X) - 1)
    k_values = list(range(2, max_k + 1))

    inertia_values = []
    silhouette_values = []

    print("\nEvaluating cluster counts...")

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(X_scaled)

        inertia_values.append(float(model.inertia_))

        score = silhouette_score(X_scaled, labels)
        silhouette_values.append(float(score))

        print(
            f"K={k} | "
            f"Inertia={model.inertia_:.2f} | "
            f"Silhouette={score:.4f}"
        )

    # Select the best silhouette score among tested K values.
    best_index = silhouette_values.index(max(silhouette_values))
    best_k = k_values[best_index]

    print("\nSelected number of clusters:", best_k)

    # Train final model.
    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10,
    )

    cluster_labels = final_model.fit_predict(X_scaled)

    df["customer_segment"] = cluster_labels

    # Save customer assignments.
    output_columns = ["customer_segment"]

    if "customer_id" in df.columns:
        output_columns.insert(0, "customer_id")

    output = df[output_columns].copy()

    output.to_csv(
        REPORT_DIR / "customer_segments.csv",
        index=False,
    )

    # Save cluster summary.
    summary = (
        df.assign(customer_segment=cluster_labels)
        .groupby("customer_segment")
        .agg(
            customer_count=("customer_segment", "size"),
            average_age=("age", "mean"),
            average_monthly_spend=("monthly_spend", "mean"),
            average_days_inactive=("days_inactive", "mean"),
        )
        .round(2)
    )

    summary.to_csv(
        REPORT_DIR / "customer_segment_summary.csv"
    )

    print("\nCUSTOMER SEGMENT SUMMARY")
    print(summary.to_string())

    # Save elbow chart.
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertia_values, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.title("K-Means Elbow Method")
    plt.xticks(k_values)
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "kmeans_elbow_method.png",
        dpi=150,
    )
    plt.close()

    # Save silhouette chart.
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, silhouette_values, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Silhouette Score")
    plt.xticks(k_values)
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "kmeans_silhouette_scores.png",
        dpi=150,
    )
    plt.close()

    # Save a customer segment scatter plot.
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        df["monthly_spend"],
        df["days_inactive"],
        c=cluster_labels,
        alpha=0.7,
    )
    plt.xlabel("Monthly Spending")
    plt.ylabel("Days Inactive")
    plt.title("Customer Segments")
    plt.colorbar(scatter, label="Customer Segment")
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "customer_segments_visualization.png",
        dpi=150,
    )
    plt.close()

    # Save preprocessing and trained clustering model together.
    complete_model = {
        "preprocessor": preprocessing,
        "kmeans": final_model,
        "features": feature_columns,
    }

    joblib.dump(
        complete_model,
        MODEL_DIR / "customer_segmentation_model.joblib",
    )

    metadata = {
        "algorithm": "K-Means",
        "selected_clusters": best_k,
        "selection_metric": "Silhouette Score",
        "features": feature_columns,
        "cluster_metrics": [
            {
                "k": k,
                "inertia": inertia,
                "silhouette_score": silhouette,
            }
            for k, inertia, silhouette in zip(
                k_values,
                inertia_values,
                silhouette_values,
            )
        ],
    }

    with open(
        ARTIFACT_DIR / "segmentation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nSaved model:")
    print(MODEL_DIR / "customer_segmentation_model.joblib")

    print("\nSaved customer assignments:")
    print(REPORT_DIR / "customer_segments.csv")

    print("\nCustomer segmentation completed successfully.")


if __name__ == "__main__":
    train_customer_segmentation()
